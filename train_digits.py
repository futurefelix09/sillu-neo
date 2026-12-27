"""Trains several digit readers and keeps the best balance of accuracy and energy.

It takes a few minutes. It also chooses how close the two best scores must be
before the chip says "?" (not sure) instead of guessing.

The choice uses 5,000 practice images kept out of training. The official test
images are not touched here, so the final score in run_digits.py is fair.
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # we run 3 trainings at once

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from chip import compile_model, energy_nj
from digits.data import crop, load
from digits.model import predict, train, varied_batches

MODEL = Path(__file__).parent / "digits" / "model.npz"
# (picture side in pixels, hidden size)
DESIGNS = [(20, 128), (20, 96), (20, 64)]
EPOCHS = 50
UNSURE_PERCENT = 1.5  # say "?" for about this many pictures
ALLOWED_LOSS = 0.1  # accept this much less accuracy (in points) to save energy


def try_design(design):
    side, hidden = design
    images, labels = load("train")
    rng = np.random.default_rng(0)
    batches = varied_batches(images[:-5000], labels[:-5000], side, rng, EPOCHS)
    layers = train([side * side, hidden, 10], batches, EPOCHS * (55000 // 128),
                   rng, use_bias=False)
    model = compile_model(layers, crop(images[:2000], side), grid_size=4,
                          one_at_a_time=True)
    pixels, answers = crop(images[-5000:], side), labels[-5000:]
    scores, report = model.run(pixels)
    guesses = scores.argmax(axis=1)
    order = np.sort(scores, axis=1)
    margin = order[:, -1] - order[:, -2]
    unsure = int(np.percentile(margin, UNSURE_PERCENT))
    energy = sum(energy_nj(report, model.memory_bytes, pixels.size).values())
    return {
        "design": design, "layers": layers, "unsure": unsure,
        "sure": 100 * (guesses == answers)[margin >= unsure].mean(),
        "normal": 100 * (predict(layers, pixels) == answers).mean(),
        "chip": 100 * (guesses == answers).mean(),
        "memory_kb": model.memory_bytes / 1024,
        "energy": energy / len(pixels),
    }


if __name__ == "__main__":
    load("train")  # download once, before the workers start
    with ProcessPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(try_design, DESIGNS))

    best = max(r["chip"] for r in results)
    good = [r for r in results if r["chip"] >= best - ALLOWED_LOSS]
    chosen = min(good, key=lambda r: r["energy"])

    print("Accuracy on 5,000 practice images. Energy is an estimate.\n")
    print("Picture  Hidden  Normal PC  On chip  When sure  Memory    Energy per image")
    for r in results:
        side, hidden = r["design"]
        print(f"{side}x{side}   {hidden:>6}   {r['normal']:>7.2f}%  {r['chip']:>6.2f}%"
              f"  {r['sure']:>8.2f}%  {r['memory_kb']:>4.0f} KB   {r['energy']:>8.1f} nJ"
              f"{'   <- chosen' if r is chosen else ''}")

    np.savez(MODEL, side=chosen["design"][0], unsure=chosen["unsure"],
             w1=chosen["layers"][0][0], w2=chosen["layers"][1][0])
    print("\nSaved to", MODEL)
