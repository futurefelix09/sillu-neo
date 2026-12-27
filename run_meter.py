"""The chip reads water meter digits from days it has never seen.

    python run_meter.py        the Python chip reads all test photos
    python run_meter.py soc    our Verilog SoC also reads some of them
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from chip import compile_model, energy_nj
from digits.model import predict
from hardware.soc import SocChip
from meter.data import TALL, WIDE, load, score, to_pixels

ON_SOC = 24


def meter_reader():
    saved = np.load(Path(__file__).parent / "meter" / "model.npz")
    layers = [(saved["w1"], None), (saved["w2"], None)]
    model = compile_model(layers, to_pixels(load("train")[0][:2000]), grid_size=4,
                          one_at_a_time=True)
    return model, layers, int(saved["unsure"])


if __name__ == "__main__":
    model, layers, unsure = meter_reader()
    windows, positions = load("test")
    pixels = to_pixels(windows)
    scores, report = model.run(pixels)
    guesses, order = scores.argmax(axis=1), np.sort(scores, axis=1)
    sure = order[:, -1] - order[:, -2] >= unsure
    result = score(guesses, positions, sure)

    print("One test photo, as the chip sees it:")
    for row in pixels[0].reshape(TALL, WIDE):
        print("  " + "".join(" .:*#"[value // 26] * 2 for value in row))
    print(f"The chip says {guesses[0]}. The wheel was at {positions[0]:.2f}.\n")
    for name, title in (("clear", "Clear digits"), ("turned", "Half-turned digits")):
        r = result[name]
        print(f"{title}: {r['photos']} photos")
        print(f"  Right: {r['right']:.1f}% ({r['wrong']} mistakes)")
        print(f"  With \"?\" allowed: it answers {r['answered']:.1f}%,"
              f" with {r['wrong_when_sure']} mistakes")
    normal = score(predict(layers, pixels), positions)
    print(f"A normal computer, clear digits: {normal['clear']['right']:.1f}% right")
    energy = sum(energy_nj(report, model.memory_bytes, pixels.size).values()) / len(pixels)
    print(f"Chip energy per digit (estimate, no camera or light): {energy:.0f} nJ")

    if "soc" in sys.argv[1:]:
        some = np.linspace(0, len(pixels) - 1, ON_SOC).astype(int)  # evenly spread
        python = [str(g) if s else "?" for g, s in zip(guesses[some], sure[some])]
        soc = SocChip(model, "soc_meter", unsure=unsure)
        with ThreadPoolExecutor(3) as pool:
            parts = list(pool.map(soc.read, np.array_split(pixels[some], 3)))
        answers = [a for part in parts for a, _ in part]
        print("\nOur Verilog SoC, one photo at a time:")
        print("  SoC says:    ", *answers)
        print("  Python chip: ", *python)
        print("  Wheel at:    ", *(f"{p:.1f}" for p in positions[some]))
        print("  Same as Python:", "yes" if answers == python else "NO")
        print(f"  Ticks from the end of a photo to its answer: {parts[0][0][1]:,}")
