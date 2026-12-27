"""Trains the water meter reader. It takes about a minute.

First it makes many spoiled copies of the training photos (tilt, blur, dirt, glare).
Then it trains several sizes. The choice uses practice days kept out of training.
The test photos are not touched here, so the final score in run_meter.py is fair.
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # we run 3 jobs at once

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from chip import compile_model, energy_nj
from digits.model import train
from meter.damage import TESTS, damage_batch, spoil
from meter.data import PIXELS, balanced_pick, load, load_white, score, shares, to_pixels
from meter.number import UNSURE_STEPS, settings

MODEL = Path(__file__).parent / "meter" / "model.npz"
POOL = Path(__file__).parent / "data" / "meter" / "pool.npz"  # deleted at the end
HIDDEN = (256, 192, 128)
BATCH = 128
WHITE_SHARE = 40  # this many pictures of each batch show a white wheel
POOL_BATCHES = 420  # for each of the 3 workers
STEPS = 15000
ALLOWED_LOSS = 0.3  # accept this much less accuracy (in points) for a smaller model
SINGLE_UNSURE = 1.25  # say "?" below this lead. Same scale as UNSURE_STEPS in meter/number.py


def make_pictures(seed):
    rng = np.random.default_rng(seed)
    black, white = load("train"), load_white("train")
    pixels, answers = [], []
    for _ in range(POOL_BATCHES):
        for (windows, positions), count, bigger in ((black, BATCH - WHITE_SHARE, 0.4),
                                                    (white, WHITE_SHARE, 0)):
            pick = balanced_pick(positions, rng, count)
            spoiled = damage_batch(windows[pick].astype(np.float32), rng, bigger)
            pixels.append(to_pixels(spoiled))
            answers.append(positions[pick])
    return np.concatenate(pixels), np.concatenate(answers)


def try_size(hidden):
    with np.load(POOL) as pool:
        pixels, answers = pool["pixels"], shares(pool["positions"])
    rng = np.random.default_rng(0)
    picks = (rng.integers(0, len(pixels), BATCH) for _ in range(STEPS))
    layers = train([PIXELS, hidden, 10], ((pixels[p], answers[p]) for p in picks),
                   STEPS, rng, use_bias=False)
    model = compile_model(layers, to_pixels(load("train")[0][:2000]), grid_size=4,
                          one_at_a_time=True)
    _, limit = settings(model, layers, to_pixels(load("train")[0][:2000]))
    unsure = int(round(limit / UNSURE_STEPS * SINGLE_UNSURE))

    # Practice days: clean, and with each kind of problem used in training.
    windows, positions = load("practice")
    right = []
    for name, (_, trained) in TESTS.items():
        if not trained:
            continue
        picture = to_pixels(spoil(windows, name))
        scores, report = model.run(picture)
        r = score(scores.argmax(axis=1), positions)
        right.append((r["clear"]["right"] + r["turned"]["right"]) / 2)
        if len(right) == 1:  # the clean photos
            clean = right[0]
            energy = sum(energy_nj(report, model.memory_bytes, picture.size).values())
    # The white wheels count as much as one more kind of problem.
    windows, positions = load_white("practice")
    guesses = model.run(to_pixels(windows))[0].argmax(axis=1)
    white = 100 * (guesses == positions).reshape(-1, 4).mean(axis=0)  # for each wheel
    right.append(white.mean())
    return {"hidden": hidden, "layers": layers, "unsure": unsure, "clean": clean, "white": white,
            "all": np.mean(right), "energy": energy / len(positions),
            "memory_kb": model.memory_bytes / 1024}


if __name__ == "__main__":
    try:
        with ProcessPoolExecutor(max_workers=3) as pool:
            parts = list(pool.map(make_pictures, range(3)))
            np.savez(POOL, pixels=np.concatenate([a for a, _ in parts]),
                     positions=np.concatenate([b for _, b in parts]))
            results = list(pool.map(try_size, HIDDEN))
    finally:
        POOL.unlink(missing_ok=True)

    best = max(r["all"] for r in results)
    chosen = min((r for r in results if r["all"] >= best - ALLOWED_LOSS),
                 key=lambda r: r["memory_kb"])
    print("Practice days, on the chip. Energy is an estimate.\n")
    print("Hidden  Clean photos  White wheels  With problems  Memory   Energy per digit")
    for r in results:
        print(f"{r['hidden']:>6}  {r['clean']:>11.2f}%  {r['white'].mean():>11.2f}%  {r['all']:>12.2f}%  {r['memory_kb']:>3.0f} KB"
              f"   {r['energy']:>8.1f} nJ{'   <- chosen' if r is chosen else ''}")
    np.savez(MODEL, unsure=chosen["unsure"], w1=chosen["layers"][0][0], w2=chosen["layers"][1][0])
    print("\nSaved to", MODEL)
