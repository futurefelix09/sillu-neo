"""The chip reads real photos of a whole water meter, from days it has never seen.

    python run_full.py        the Python chip reads all test photos
    python run_full.py soc    our Verilog SoC also reads some of them

This meter also sends its reading by radio, in steps of 100. So we can check the
chip without trusting any AI. The last two digits are checked against the photo
owner's answers, which come partly from a person and partly from another AI.
"""
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from hardware.soc import SocChip
from meter.data import load, load_full, to_pixels
from meter.number import read_numbers, settings
from run_meter import meter_reader
from run_number import as_text

ON_SOC = 6


def read_full(kind):
    """Returns a dictionary with everything about the photos and the chip's readings."""
    model, layers, _ = meter_reader()
    limits, unsure = settings(model, layers, to_pixels(load("train")[0][:2000]))
    full = load_full(kind)
    count, wheels = full["windows"].shape[:2]
    pixels = to_pixels(full["windows"].reshape(-1, *full["windows"].shape[2:]))
    scores = model.run(pixels)[0].reshape(count, wheels, 10)
    digits, sure = read_numbers(scores, limits, unsure)
    places = 10 ** np.arange(wheels)[::-1]
    return full | {"model": model, "limits": limits, "unsure": unsure, "digits": digits,
                   "sure": sure, "pixels": pixels.reshape(count, wheels, -1),
                   "reading": digits @ places, "owner": full["label"] @ places}


if __name__ == "__main__":
    r = read_full("test")
    found = r["seen"] > 0
    reading, count = r["reading"], len(r["reading"])
    # 20: the radio is a moment older or newer than the photo.
    radio = found & (reading >= r["radio_low"] - 20) & (reading <= r["radio_high"] + 20)
    owner = found & (abs(reading - r["owner"]) <= 1)
    answered = found & r["sure"].all(axis=1)
    print(f"{count} photos of the whole meter, {len(set(t[:10] for t in r['time']))} days")
    print(f"  All 8 wheels found:            {100 * found.mean():.1f}%")
    print(f"  Fits the meter's own radio:    {100 * radio.mean():.1f}%")
    print(f"  Same as the owner's answer,")
    print(f"    give or take 1:              {100 * owner.mean():.1f}%")
    print(f"  With \"?\" allowed: it answers   {100 * answered.mean():.1f}%, and"
          f" {(answered & ~radio).sum()} of those do not fit the radio")
    print(f"  Different numbers in the test: {len(np.unique(reading))}")
    print("\nWhere the chip and the owner differ by more than 1 (look at the photo to decide):")
    for i in np.flatnonzero(~owner):
        print(f"  {r['time'][i]}   chip {reading[i]:08d}   owner {r['owner'][i]:08d}")

    if "soc" in sys.argv[1:]:
        some = np.linspace(0, count - 1, ON_SOC).astype(int)  # evenly spread
        python = as_text(r["digits"][some], r["sure"][some])
        soc = SocChip(r["model"], "soc_full", unsure=r["unsure"], wheels=r["digits"].shape[1],
                      limits=r["limits"])
        with ThreadPoolExecutor(3) as pool:
            parts = list(pool.map(soc.read_numbers, np.array_split(r["pixels"][some], 3)))
        results = [x for part in parts for x in part]
        print("\nOur Verilog SoC:")
        print("  Owner's answer   SoC says   Python chip   Radio says")
        for i, (text, _), expected in zip(some, results, python):
            print(f"  {r['owner'][i]:08d}         {text}   {expected}      "
                  f"{r['radio_low'][i]:08d} to {r['radio_high'][i]:08d}")
        print("  Same as Python:", "yes" if [t for t, _ in results] == python else "NO")
