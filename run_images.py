"""The smarter digit reader of Sillu Neo (image layers), against the older one. And the same
reader with weights of half the size (4 bits).

    python run_images.py     10,000 official test pictures that no model has trained on

Train it again with train_images.py.
"""
from pathlib import Path

import numpy as np

from chip.energy import energy_nj
from chip.engine import for_fast_engine
from chip.half import half_size
from chip.images import ImageModel
from digits.data import crop, load
from digits.image_model import fold
from graphics.gpu import CLOCK_MHZ


def image_program():
    """Returns (model, picture side, how close two scores are when it is unsure)."""
    saved = np.load(Path(__file__).parent / "digits" / "image_model.npz")
    side = int(saved["side"])
    layers = [(saved[f"w{i}"], saved[f"b{i}"], int(s)) for i, s in enumerate(saved["strides"])]
    examples = fold(crop(load("train")[0][:1000], side), side)
    return ImageModel(layers, side // 2, 4, examples), side, int(saved["unsure"])


def judge(scores, unsure, labels):
    order = np.sort(scores, axis=1)
    sure = order[:, -1] - order[:, -2] >= unsure
    right = scores.argmax(axis=1) == labels
    return right, sure


if __name__ == "__main__":
    from run_hardware import digit_program
    images, labels = load("t10k")
    old, old_side, old_unsure = digit_program()
    new, side, unsure = image_program()
    pixels, folded = crop(images, old_side), fold(crop(images, side), side)
    old_scores, new_scores = old.run(pixels)[0], new.scores(folded)

    # The quick way of counting must give the same scores as the chip, command by command.
    small = half_size(new)
    small_scores = small.scores(folded)
    _, first_report = old.run(pixels[:1])
    ticks, memory = [first_report.total_ticks], [old.memory_bytes]
    energy = [sum(energy_nj(first_report, old.memory_bytes, 0).values())]
    for model, quick in ((new, new_scores), (small, small_scores)):
        fast = for_fast_engine(model)                           # the engine of Sillu Neo
        slow, reports = fast.run(folded[:100])
        if not np.array_equal(slow, quick[:100]):
            raise SystemExit("The quick scores and the chip do not agree!")
        ticks.append(np.mean([r.total_ticks for r in reports]))
        memory.append(fast.memory_bytes)
        energy.append(np.mean([sum(energy_nj(r, fast.memory_bytes, 0).values()) for r in reports]))

    print(f"{'10,000 new pictures':<34}{'old AI':>12}{'smarter AI':>12}{'half size':>12}")
    rows = [judge(old_scores, old_unsure, labels), judge(new_scores, unsure, labels), judge(small_scores, unsure, labels)]
    for label, cells in (
            ("Right", [f"{100 * r.mean():.2f}%" for r, _ in rows]),
            ("Mistakes", [f"{(~r).sum()}" for r, _ in rows]),
            ('Says "?"', [f"{(~s).sum()}" for _, s in rows]),
            ("Mistakes when it is sure", [f"{(s & ~r).sum()}" for r, s in rows]),
            ("Memory", [f"{m / 1024:.0f} KB" for m in memory]),
            ("Ticks for one picture", [f"{t:,.0f}" for t in ticks]),
            (f"Time at {CLOCK_MHZ} MHz (estimate)", [f"{t / CLOCK_MHZ / 1000:.2f} ms" for t in ticks]),
            ("Energy for one picture (estimate)", [f"{e:.0f} nJ" for e in energy])):
        print(f"{label:<34}" + "".join(f"{cell:>12}" for cell in cells))
