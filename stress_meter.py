"""Tests the meter reader with photos spoiled on purpose.

    python stress_meter.py              final test photos
    python stress_meter.py practice     practice photos, for choosing settings
"""
import sys

import numpy as np

from meter.damage import TESTS, spoil
from meter.data import load, score, to_pixels
from run_meter import meter_reader

if __name__ == "__main__":
    model, _, unsure = meter_reader()
    windows, positions = load("practice" if "practice" in sys.argv[1:] else "test")
    print(f"{'':<21}{'Always answers':^26}{'With ? allowed':^36}")
    print(f"{'':<21}{'clear':>12}{'half-turned':>14}{'clear answered':>18}{'wrong answers':>18}")
    for name, (_, trained) in TESTS.items():
        scores, _ = model.run(to_pixels(spoil(windows, name)))
        order = np.sort(scores, axis=1)
        r = score(scores.argmax(axis=1), positions, order[:, -1] - order[:, -2] >= unsure)
        wrong = r["clear"]["wrong_when_sure"] + r["turned"]["wrong_when_sure"]
        print(f"{name + ('' if trained else ' *'):<21}{r['clear']['right']:>11.1f}%"
              f"{r['turned']['right']:>13.1f}%{r['clear']['answered']:>17.1f}%"
              f"{wrong:>11} of {len(positions)}")
    print("* this kind of problem is never used in training")
