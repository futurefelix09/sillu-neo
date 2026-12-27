"""Sillu-T1: train the chip on your own data.

    python sillu.py example                    make two small practice sets in my_data
    python sillu.py train my_data/shapes       learn from pictures, one folder per answer
    python sillu.py train my_data/motor.csv    learn from a table, answers in the last column
    python sillu.py ask shapes photo.png       ask the trained chip about new pictures
    python sillu.py ask motor new.csv          ... or about new rows
    python sillu.py build shapes               make the Verilog chip files, and check them
    python sillu.py build shapes --fpga        also check that it fits on a small FPGA

Everything about a trained chip is saved in my_chips/NAME.
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # we run 3 trainings at once

import argparse
import csv
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from chip import compile_model
from digits.model import train
from hardware.soc import ANSWERS, SocChip

PROJECT = Path(__file__).resolve().parent
CHIPS, DATA = PROJECT / "my_chips", PROJECT / "my_data"
PICTURES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
EDGE = 2          # spare pixels on each side, so training can move pictures a little
FEWEST = 10       # examples needed for each answer
STEPS, BATCH = 3000, 64
ALLOWED_LOSS = 1  # accept this many points less accuracy for a smaller model
FPGA_KB = 100     # a small FPGA has about this much memory


class Problem(Exception):
    """Something the user can fix. Shown without technical details."""


# ---- Reading data. Everything becomes rows of whole numbers, 0 to 127. ----

def read_picture(path, side, colour):
    """Shrink a picture to a small square and use its full range of brightness."""
    try:
        with Image.open(path) as picture:
            picture = ImageOps.exif_transpose(picture).convert("RGBA")
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        raise Problem(f"cannot read the picture {path}: {error}")
    white = Image.new("RGBA", picture.size, "white")
    picture = Image.alpha_composite(white, picture).convert("RGB" if colour else "L")
    size = side + 2 * EDGE
    x = np.asarray(picture.resize((size, size), Image.Resampling.BOX), dtype=np.float32)
    low, high = np.percentile(x, (2, 98))
    x = np.clip((x - low) / max(high - low, 16), 0, 1) * 127
    return np.rint(x).astype(np.int8).reshape(size, size, -1)


def cut(pictures, right=EDGE, down=EDGE):
    """Cut the spare edge off. Moving the cut moves the picture."""
    side = pictures.shape[1] - 2 * EDGE
    return pictures[:, down:down + side, right:right + side].reshape(len(pictures), -1)


def read_table(path):
    """Returns (column names, rows of text)."""
    try:
        with open(path, newline="", encoding="utf-8-sig") as file:
            rows = [[cell.strip() for cell in row] for row in csv.reader(file) if any(row)]
    except (OSError, UnicodeDecodeError, csv.Error) as error:
        raise Problem(f"cannot read the table {path}: {error}")
    if len(rows) < 2:
        raise Problem(f"{path} needs a first line with column names, then rows")
    for number, row in enumerate(rows, 1):
        if len(row) != len(rows[0]):
            raise Problem(f"{path}, row {number}: has {len(row)} cells instead of {len(rows[0])}")
    return rows[0], rows[1:]


def to_numbers(rows, columns, path):
    numbers = np.empty((len(rows), len(columns)))
    for i, row in enumerate(rows):
        for j, name in enumerate(columns):
            try:
                numbers[i, j] = float(row[j])
            except ValueError:
                numbers[i, j] = np.nan
            if not np.isfinite(numbers[i, j]):
                raise Problem(f'{path}, row {i + 2}, column "{name}": '
                              f'"{row[j]}" is not a number')
    return numbers


def squeeze(numbers, low, high):
    """Turn each column into 0..127, using the range seen in training."""
    share = (numbers - low) / np.where(high > low, high - low, 1)
    return np.rint(np.clip(share, 0, 1) * 127).astype(np.int8)


def read_examples(path, side, colour):
    """Returns (what the data is, inputs, answers as text)."""
    path = Path(path)
    if path.is_dir():
        inputs, answers = [], []
        for folder in sorted(p for p in path.iterdir() if p.is_dir()):
            for file in sorted(folder.iterdir()):
                if file.suffix.lower() in PICTURES:
                    inputs.append(read_picture(file, side, colour))
                    answers.append(folder.name)
        if not inputs:
            raise Problem(f"{path} needs one folder of pictures for each answer")
        return {"kind": "pictures", "side": side, "colour": colour}, np.array(inputs), answers
    if path.suffix.lower() != ".csv":
        raise Problem(f"{path} is not a folder of pictures or a .csv table")
    columns, rows = read_table(path)
    if len(columns) < 2:
        raise Problem(f"{path} needs at least one column of numbers, then the answers")
    numbers = to_numbers(rows, columns[:-1], path)
    return {"kind": "table", "columns": columns[:-1]}, numbers, [row[-1] for row in rows]


# ---- Training ----

def split(answers, rng):
    """Share out the examples of each answer: 70% training, 15% practice, 15% test."""
    parts = [], [], []
    for answer in np.unique(answers):
        order = rng.permutation(np.flatnonzero(answers == answer))
        few = max(2, round(0.15 * len(order)))
        for part, some in zip(parts, np.split(order, [len(order) - 2 * few, len(order) - few])):
            part.extend(some)
    return [np.array(part) for part in parts]


def batches(inputs, answers, rng):
    """Every answer comes up equally often. Small changes stop learning by heart."""
    groups = [np.flatnonzero(answers == a) for a in range(answers.max() + 1)]
    for _ in range(STEPS):
        chosen = rng.integers(0, len(groups), BATCH)
        pick = np.array([rng.choice(groups[a]) for a in chosen])
        x = inputs[pick]
        x = cut(x, *rng.integers(0, 2 * EDGE + 1, 2)) if x.ndim == 4 else x
        yield np.clip(x + rng.normal(0, 3, x.shape), 0, 127).astype(np.float32), chosen


def pad(rows):
    """The chip takes inputs in groups of 4, so fill up with zeros."""
    return np.pad(rows, ((0, 0), (0, -rows.shape[1] % 4)))


def try_size(job):
    hidden, inputs, answers, practice, practice_answers = job
    rng = np.random.default_rng(0)
    width = (cut(inputs[:1]) if inputs.ndim == 4 else inputs[:1]).shape[1]
    layers = train([width, hidden, answers.max() + 1], batches(inputs, answers, rng), STEPS, rng)
    layers[0] = (np.pad(layers[0][0], ((0, -width % 4), (0, 0))), layers[0][1])
    ready = pad(cut(inputs) if inputs.ndim == 4 else inputs)
    model = compile_model(layers, ready[:2000], grid_size=4, one_at_a_time=True)
    scores = model.run(pad(cut(practice) if practice.ndim == 4 else practice))[0]
    right, lead = scores.argmax(axis=1) == practice_answers, leads(scores)
    unsure = int(np.percentile(lead[right], 5)) if right.any() else 0
    return {"hidden": hidden, "layers": layers, "shifts": model.shifts, "unsure": unsure,
            "right": 100 * right.mean(), "kb": model.memory_bytes / 1024}


def leads(scores):
    """How far the best score is ahead of the second best."""
    order = np.sort(scores.astype(np.int64), axis=1)
    return order[:, -1] - order[:, -2]


def train_chip(path, name, test_path=None, side=20, colour=False):
    """Train, test and save. Returns the test results."""
    if not 8 <= side <= 64:
        raise Problem("--side must be 8 to 64")
    about, inputs, answers = read_examples(path, side, colour)
    names, answers = np.unique(answers, return_inverse=True)
    if not 2 <= len(names) <= len(ANSWERS):
        raise Problem(f"the chip picks from 2 to {len(ANSWERS)} answers, but this data has {len(names)}")

    # The same example in training and in the test would make the score look too good.
    first = np.sort(np.unique(inputs.reshape(len(inputs), -1), axis=0, return_index=True)[1])
    copies = len(inputs) - len(first)
    inputs, answers = inputs[first], answers[first]
    counts = np.bincount(answers, minlength=len(names))
    if counts.min() < FEWEST:
        raise Problem(f'"{names[counts.argmin()]}" has only {counts.min()} different examples. '
                      f"Each answer needs {FEWEST} or more, and hundreds is much better")

    learn, practice, test = split(answers, np.random.default_rng(0))
    test_inputs, test_answers = inputs[test], answers[test]
    if test_path is not None:
        learn = np.concatenate([learn, test])  # all of the first set can be used to learn
        other, test_inputs, test_answers = read_examples(test_path, side, colour)
        if other != about:
            raise Problem("the test data must look like the training data (same kind, same columns)")
        unknown = set(test_answers) - set(names)
        if unknown:
            raise Problem(f"the test data has answers that are not in training: {sorted(unknown)}")
        test_answers = np.searchsorted(names, test_answers)
    if about["kind"] == "table":
        low, high = inputs[learn].min(axis=0), inputs[learn].max(axis=0)
        about |= {"low": low, "high": high}
        inputs, test_inputs = squeeze(inputs, low, high), squeeze(test_inputs, low, high)

    print(f"{len(inputs)} examples, {len(names)} answers" + (f" ({copies} exact copies left out)" if copies else ""))
    print("Training three sizes...\n")
    sizes = (32, 64, 128) if about["kind"] == "pictures" else (16, 32, 64)
    jobs = [(h, inputs[learn], answers[learn], inputs[practice], answers[practice]) for h in sizes]
    with ProcessPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(try_size, jobs))
    best = max(r["right"] for r in results)
    chosen = next(r for r in results if r["right"] >= best - ALLOWED_LOSS)  # the smallest
    print("  Size   Right on practice examples   Memory")
    for r in results:
        print(f"  {r['hidden']:>4}   {r['right']:>25.1f}%   {r['kb']:>5.1f} KB"
              + ("   <- chosen" if r is chosen else ""))

    folder = CHIPS / name
    folder.mkdir(parents=True, exist_ok=True)
    weights = {f"{kind}{i}": part for i, layer in enumerate(chosen["layers"], 1)
               for kind, part in zip("wb", layer)}
    np.savez(folder / "model.npz", names=names, unsure=chosen["unsure"],
             shifts=chosen["shifts"], **about, **weights)

    trained = TrainedChip(name)  # test the saved file, not what is still in memory
    guesses, sure = trained.answer(cut(test_inputs) if test_inputs.ndim == 4 else test_inputs)
    right = guesses == test_answers
    common = np.bincount(test_answers).max() / len(test_answers)
    print(f"\nFinal test, {len(right)} examples it has never seen:")
    print(f"  Right:                 {100 * right.mean():.1f}%")
    print(f"  Always the same guess: {100 * common:.1f}%   (the chip must beat this)")
    print(f'  With "?" allowed:      it answers {100 * sure.mean():.1f}%, '
          f"and {(sure & ~right).sum()} of those are wrong\n")
    for i, answer in enumerate(names):
        mine = test_answers == i
        print(f"  {answer}: {right[mine].sum()} of {mine.sum()}")
    if len(right) < 100:
        print("\nThis is a small test, so the real score could be quite different.")
    if test_path is None:
        print("Near-copies (such as photos taken seconds apart) can make the score look too good.\n"
              "For a fair test, use --test with data from another day or place.")
    print(f"\nSaved to {folder}")
    return {"right": right.mean(), "sure": sure.mean(), "tested": len(right)}


# ---- Using a trained chip ----

class TrainedChip:
    def __init__(self, name):
        path = CHIPS / name / "model.npz"
        if not path.exists():
            raise Problem(f'there is no trained chip called "{name}". First run: python sillu.py train ...')
        with np.load(path) as saved:  # numbers and text only, so files from others are safe to open
            self.saved = {key: saved[key] for key in saved.files}
        s = self.saved
        self.name, self.names, self.unsure = name, s["names"].tolist(), int(s["unsure"])
        self.kind = str(s["kind"])
        self.model = compile_model([(s["w1"], s["b1"]), (s["w2"], s["b2"])], None, grid_size=4,
                                   one_at_a_time=True, shifts=s["shifts"].tolist())

    def read(self, things):
        """Turn pictures, or one table, into chip inputs. Returns (labels, inputs)."""
        s = self.saved
        if self.kind == "pictures":
            files = []
            for path in map(Path, things):
                files += (sorted(p for p in path.rglob("*") if p.suffix.lower() in PICTURES)
                          if path.is_dir() else [path])
            if not files:
                raise Problem("there are no pictures to read")
            pictures = [read_picture(f, int(s["side"]), bool(s["colour"])) for f in files]
            return [f.name for f in files], pad(cut(np.array(pictures)))
        labels, parts, wanted = [], [], s["columns"].tolist()
        for path in things:
            columns, rows = read_table(path)
            if columns[:len(wanted)] != wanted:
                raise Problem(f"{path} must start with these columns: {', '.join(wanted)}")
            parts.append(squeeze(to_numbers(rows, wanted, path), s["low"], s["high"]))
            labels += [f"{Path(path).name} row {i}" for i in range(2, len(rows) + 2)]
        return labels, pad(np.concatenate(parts))

    def answer(self, inputs):
        """Returns (number of each answer, whether the chip is sure)."""
        scores = self.model.run(pad(inputs))[0]
        return scores.argmax(axis=1), leads(scores) >= self.unsure


def ask(name, things):
    chip = TrainedChip(name)
    labels, inputs = chip.read(things)
    for label, guess, sure in zip(labels, *chip.answer(inputs)):
        print(f"{label}: " + (chip.names[guess] if sure else f"?  (not sure, maybe {chip.names[guess]})"))


def build(name, things=(), fpga=False):
    """Make the chip files, and check the Verilog chip against the Python chip."""
    chip = TrainedChip(name)
    rng = np.random.default_rng(0)
    count = chip.model.sizes[0]
    # Made-up inputs, from nearly empty to full. They test the chip, not the model.
    inputs = np.array([rng.integers(0, 128, count) * (rng.random(count) < share)
                       for share in (0.1, 0.4, 0.7, 1)], dtype=np.int8)
    if things:
        inputs = np.concatenate([chip.read(things)[1][:8], inputs])
    soc = SocChip(chip.model, f"user_{name}", unsure=chip.unsure)
    folder = CHIPS / name / "verilog"
    soc.export(folder)
    key = "".join(f"{ANSWERS[i]} = {answer}\n" for i, answer in enumerate(chip.names))
    (folder / "answers.txt").write_text(
        f"Sillu-T1, trained as \"{name}\". The top module is \"board\".\n\n"
        f"Send {count} bytes (0 to 127) to serial_in. One character comes back on serial_out:\n\n"
        f"{key}? = not sure\nE = error (then the chip stops until it is reset)\n\n"
        "Serial speed = clock speed / TICKS_PER_BIT (see board.v). One start bit, 8 bits, one stop bit.\n",
        encoding="utf-8")
    print(f"Chip files saved to {folder}")

    guesses, sure = chip.answer(inputs)
    python = "".join(ANSWERS[g] if s else "?" for g, s in zip(guesses, sure))
    verilog = "".join(answer for answer, _ in soc.read(inputs))
    print(f"  Python chip says:  {python}\n  Verilog chip says: {verilog}")
    print("  Same:", "yes" if python == verilog else "NO")
    kb = chip.model.memory_bytes / 1024
    print(f"  Memory for the model: {kb:.1f} KB"
          + (". Probably too big for a small FPGA: train again with a smaller --side" if kb > FPGA_KB else ""))
    if fpga:
        try:
            mhz, used = soc.fit_on_fpga()
        except RuntimeError:
            raise Problem("it does not fit on a small FPGA (Lattice ECP5-25F)")
        print(f"\nIt fits on a small FPGA (Lattice ECP5-25F), at about {mhz:.0f} MHz. Estimates:")
        for part, label in (("TRELLIS_COMB", "Logic"), ("DP16KD", "Memory blocks"), ("MULT18X18D", "Multipliers")):
            print(f"  {label:<14}{used[part]['used']:>7,} of {used[part]['available']:,}")
    return python == verilog


# ---- Practice data, made up by the computer ----

def make_examples():
    rng = np.random.default_rng(0)
    for shape in ("circle", "square", "triangle"):
        folder = DATA / "shapes" / shape
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(150):
            back, ink = rng.integers(150, 256), rng.integers(0, 100)
            picture = Image.new("L", (64, 64), int(back))
            x, y, r, turn = *rng.uniform(26, 38, 2), rng.uniform(12, 22), rng.uniform(-0.3, 0.3)
            if shape == "circle":
                ImageDraw.Draw(picture).ellipse((x - r, y - r, x + r, y + r), fill=int(ink))
            else:
                corners = 4 if shape == "square" else 3
                angles = turn + (np.pi / 4 if corners == 4 else -np.pi / 2) + 2 * np.pi * np.arange(corners) / corners
                points = [(x + r * np.cos(a), y + r * np.sin(a)) for a in angles]
                ImageDraw.Draw(picture).polygon(points, fill=int(ink))
            noisy = np.asarray(picture) + rng.normal(0, 8, (64, 64))
            Image.fromarray(np.clip(noisy, 0, 255).astype(np.uint8)).save(folder / f"{i:03}.png")
    # Average and spread of: shake (mm/s), noise (dB), heat (C), power (A)
    motors = {"healthy": ((2, 0.5), (60, 3), (45, 5), (5, 0.4)),
              "loose bolt": ((6, 1.5), (68, 4), (47, 5), (5.1, 0.4)),
              "worn bearing": ((4.5, 1.2), (74, 4), (62, 6), (5.8, 0.5))}
    with open(DATA / "motor.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["shake", "noise", "heat", "power", "answer"])
        for answer, columns in motors.items():
            for row in np.transpose([rng.normal(a, b, 200) for a, b in columns]):
                writer.writerow([f"{v:.2f}" for v in row] + [answer])
    print(f"Made {DATA / 'shapes'} and {DATA / 'motor.csv'}\nBoth are made up by the computer, for practice only.")


def main(words=None):
    parser = argparse.ArgumentParser(prog="sillu.py", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    jobs = parser.add_subparsers(dest="job", required=True)
    jobs.add_parser("example", help="make practice data")
    job = jobs.add_parser("train", help="learn from your data")
    job.add_argument("data", help="a folder with one folder of pictures per answer, or a .csv table")
    job.add_argument("--name", help="a name for the trained chip (default: the name of the data)")
    job.add_argument("--test", help="separate data for the final test")
    job.add_argument("--side", type=int, default=20, help="shrink pictures to this many pixels (default 20)")
    job.add_argument("--colour", action="store_true", help="use colour (needs 3 times the memory)")
    job = jobs.add_parser("ask", help="ask a trained chip")
    job.add_argument("name")
    job.add_argument("things", nargs="+", help="pictures, folders or .csv tables")
    job = jobs.add_parser("build", help="make the Verilog chip files")
    job.add_argument("name")
    job.add_argument("things", nargs="*", help="pictures or tables to try on the Verilog chip")
    job.add_argument("--fpga", action="store_true", help="check that it fits on a small FPGA")
    a = parser.parse_args(words)
    try:
        if a.job == "example":
            make_examples()
            return
        name = a.name or re.sub(r"[^A-Za-z0-9_-]+", "_", Path(a.data).resolve().stem)
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise Problem("a name can only have letters, numbers, - and _")
        if a.job == "train":
            train_chip(a.data, name, a.test, a.side, a.colour)
        elif a.job == "ask":
            ask(name, a.things)
        else:
            build(name, a.things, a.fpga)
    except (Problem, FileNotFoundError) as error:
        raise SystemExit(f"Problem: {error}")


if __name__ == "__main__":
    main()
