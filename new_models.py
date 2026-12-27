"""Runs three different AI models on the chip. No commands are written by hand:
the translator in chip/compiler.py makes every program.

The first run trains the two new models. Later runs reuse them.
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # we train 2 models at once

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from chip import compile_model, energy_nj
from digits.data import crop, load
from digits.model import digit_batches, predict, train

FOLDER = Path(__file__).parent / "models"
SIDE = 20
STEPS = 8000


def sum_batches(images, labels, rng):
    """Two random pictures side by side. The answer is their sum, 0 to 18."""
    for _ in range(STEPS):
        x, answers = [], 0
        for _ in range(2):
            pick = rng.integers(0, len(images), 128)
            moved = np.roll(images[pick], rng.integers(-1, 2, 2), axis=(1, 2))
            x.append(crop(moved, SIDE))
            answers = answers + labels[pick].astype(int)
        yield np.hstack(x), answers


def train_and_save(name):
    images, labels = load("train")
    rng = np.random.default_rng(0)
    if name == "deep":
        epochs = 18
        batches = digit_batches(images, labels, SIDE, rng, epochs)
        layers = train([400, 100, 50, 10], batches, epochs * (len(images) // 128), rng)
    else:
        layers = train([800, 256, 64, 19], sum_batches(images, labels, rng), STEPS, rng)
    FOLDER.mkdir(exist_ok=True)
    np.savez(FOLDER / f"{name}.npz",
             **{f"{kind}{i}": part for i, layer in enumerate(layers, 1)
                for kind, part in zip("wb", layer)})


def load_layers(path):
    saved = np.load(path)
    layers, i = [], 1
    while f"w{i}" in saved:
        layers.append((saved[f"w{i}"], saved[f"b{i}"] if f"b{i}" in saved else None))
        i += 1
    return layers


if __name__ == "__main__":
    load("train")
    missing = [n for n in ("deep", "sum") if not (FOLDER / f"{n}.npz").exists()]
    if missing:
        print("Training", len(missing), "new models (about a minute)...")
        with ProcessPoolExecutor(max_workers=2) as pool:
            list(pool.map(train_and_save, missing))

    images, labels = load("train")
    examples = crop(images[:2000], SIDE)
    pairs = np.hstack([examples[:1000], examples[1000:]])
    images, labels = load("t10k")
    tests = crop(images, SIDE)
    test_pairs = np.hstack([tests[:5000], tests[5000:]])
    sums = labels[:5000].astype(int) + labels[5000:]

    jobs = [
        ("Digit reader", Path(__file__).parent / "digits" / "model.npz",
         examples, tests, labels),
        ("Deeper digit reader", FOLDER / "deep.npz", examples, tests, labels),
        ("Adds two digits", FOLDER / "sum.npz", pairs, test_pairs, sums),
    ]
    print(f"{'Model':<21}{'Layer sizes':<19}{'Commands':>8}{'Normal PC':>11}"
          f"{'On chip':>9}{'Memory':>9}{'Energy each':>13}")
    for name, path, sample, inputs, answers in jobs:
        layers = load_layers(path)
        model = compile_model(layers, sample)
        scores, r = model.run(inputs)
        guesses = scores.argmax(axis=1)
        energy = sum(energy_nj(r, model.memory_bytes, inputs.size).values())
        print(f"{name:<21}{'-'.join(map(str, model.sizes)):<19}{len(model.program):>8}"
              f"{100 * (predict(layers, inputs) == answers).mean():>10.2f}%"
              f"{100 * (guesses == answers).mean():>8.2f}%"
              f"{model.memory_bytes / 1024:>6.0f} KB"
              f"{energy / len(inputs):>10.1f} nJ")

    print("\nThe last model looks at two pictures and adds them:")
    for i in range(5):
        print(f"  {labels[i]} + {labels[5000 + i]} = {sums[i]:>2}"
              f"   the chip says {guesses[i]}")
    print("\nThe first commands the translator wrote for it:")
    print("\n".join("  " + line for line in model.text.splitlines()[:16]))
