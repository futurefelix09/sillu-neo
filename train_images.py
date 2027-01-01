"""Trains the smarter digit reader of Sillu Neo, which has image layers.

It tries three designs at the same time and takes about half an hour. The choice uses
5,000 practice pictures kept out of training. The official test pictures are not touched
here, so the final score in run_images.py is fair.
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # we run 3 trainings at once

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from chip.images import ImageModel
from digits.data import crop, load
from digits.image_model import fold, train
from digits.model import varied_batches

MODEL = Path(__file__).parent / "digits" / "image_model.npz"
SIDE = 26
# For each image layer: (window size, how many shapes it looks for, how far it moves)
DESIGNS = [((3, 16, 1), (3, 32, 2), (3, 64, 1)),
           ((3, 24, 1), (3, 32, 2), (3, 64, 1)),
           ((3, 32, 1), (3, 32, 2), (3, 64, 1))]
UNSURE_PERCENT = 1.0  # say "?" for about this many pictures


def try_design(job):
    design, epochs = job
    images, labels = load("train")
    rng = np.random.default_rng(0)
    batches = varied_batches(images[:-5000], labels[:-5000], SIDE, rng, epochs)
    layers = train(SIDE, design, batches, epochs * (55000 // 128), rng)
    model = ImageModel(layers, SIDE // 2, 4, fold(crop(images[:1000], SIDE), SIDE))
    answers = labels[-5000:]
    scores = model.scores(fold(crop(images[-5000:], SIDE), SIDE))
    order = np.sort(scores, axis=1)
    margin = order[:, -1] - order[:, -2]
    unsure = int(np.percentile(margin, UNSURE_PERCENT))
    right = scores.argmax(axis=1) == answers
    return {"design": design, "layers": layers, "unsure": unsure, "right": 100 * right.mean(),
            "sure": 100 * right[margin >= unsure].mean(), "memory": model.memory_bytes / 1024}


if __name__ == "__main__":
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    load("train")  # download once, before the workers start
    with ProcessPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(try_design, [(d, epochs) for d in DESIGNS]))
    chosen = max(results, key=lambda r: r["right"])
    print("Accuracy on 5,000 practice pictures, with the chip's 8-bit numbers:\n")
    for r in results:
        print(f"{'  '.join(f'{c} shapes' for _, c, _ in r['design'])}   {r['right']:.2f}%   when sure "
              f"{r['sure']:.2f}%   {r['memory']:.0f} KB{'   <- chosen' if r is chosen else ''}")
    np.savez(MODEL, side=SIDE, unsure=chosen["unsure"], strides=[s for *_, s in chosen["layers"]],
             **{f"w{i}": w for i, (w, _, _) in enumerate(chosen["layers"])},
             **{f"b{i}": b for i, (_, b, _) in enumerate(chosen["layers"])})
    print("\nSaved to", MODEL)
