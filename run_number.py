"""The chip reads whole water meter numbers, such as 04827.

    python run_number.py        the Python chip reads 2,000 numbers
    python run_number.py soc    our Verilog SoC also reads some of them

The numbers are put together from single-wheel photos of days the AI has never
seen. The photos come from one meter, and each one is used many times.
"""
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from hardware.soc import SocChip
from meter.damage import TESTS, spoil
from meter.data import load, to_pixels
from meter.number import WHEELS, build_numbers, check_numbers, read_numbers, settings
from run_meter import meter_reader

NUMBERS = 1000  # of each kind
ON_SOC = 12


def as_text(digits, sure):
    return ["".join(str(d) if s else "?" for d, s in zip(*row)) for row in zip(digits, sure)]


if __name__ == "__main__":
    model, layers, _ = meter_reader()
    limits, unsure = settings(model, layers, to_pixels(load("train")[0][:2000]))
    windows, _ = load("test")
    rng = np.random.default_rng(2026)
    kinds = {"Last wheel at 0 to 9 (parked)": build_numbers("test", NUMBERS, rng, 0),
             "Last wheel between 9 and 0": build_numbers("test", NUMBERS, rng, 1)}
    scores = {name: model.run(to_pixels(spoil(windows, name)))[0] for name in TESTS}

    for title, (rows, values) in kinds.items():
        print(f"{title}: {NUMBERS} numbers, made from {len(np.unique(rows))} photos")
        print(f"  {'':<21}{'Without the rule':>17}{'With it':>9}{'With ?: answered':>18}{'wrong':>7}{'by more than 1':>16}")
        for name in TESTS:
            wheels = scores[name][rows]
            digits, sure = read_numbers(wheels, limits, unsure)
            right, answered = check_numbers(digits, sure, values)
            # Without the rule: the last wheel is read the same way, but every other
            # wheel simply gets the digit that looks best.
            plain = np.column_stack([wheels.argmax(axis=2)[:, :-1], digits[:, -1]])
            alone, _ = check_numbers(plain, sure, values)
            off = abs(digits @ 10 ** np.arange(WHEELS)[::-1] - values + 0.5) % 10 ** WHEELS
            far = (off > 2) & (off < 10 ** WHEELS - 2)
            print(f"  {name + ('' if TESTS[name][1] else ' *'):<21}{100 * alone.mean():>16.1f}%"
                  f"{100 * right.mean():>8.1f}%{100 * answered.mean():>17.1f}%"
                  f"{(answered & ~right).sum():>7}{(answered & ~right & far).sum():>16}")
        print()
    print("* this kind of problem is never used in training")

    if "soc" in sys.argv[1:]:
        rows, values = (np.concatenate([k[i][:ON_SOC // 2] for k in kinds.values()]) for i in (0, 1))
        python = as_text(*read_numbers(scores["As they are"][rows], limits, unsure))
        soc = SocChip(model, "soc_meter", unsure=unsure, wheels=WHEELS, limits=limits)
        pixels = to_pixels(windows)[rows]
        with ThreadPoolExecutor(3) as pool:
            parts = list(pool.map(soc.read_numbers, np.array_split(pixels, 3)))
        results = [r for part in parts for r in part]
        print("\nOur Verilog SoC:")
        print("  Real meter   SoC says   Python chip")
        for value, (text, _), expected in zip(values, results, python):
            print(f"  {value:08.2f}     {text}      {expected}")
        print("  Same as Python:", "yes" if [t for t, _ in results] == python else "NO")
        print(f"  Ticks from the end of the last photo to the number: {results[0][1]:,}")
        print(f"  The processor's own program: {soc.firmware_words} instructions")
