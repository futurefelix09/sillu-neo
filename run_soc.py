"""The system on a chip reads digits by itself. The computer only plays the
part of a camera: it sends pictures over one wire and listens on another.

    python run_soc.py        read digits
    python run_soc.py fpga   also check that it fits on a small FPGA,
                             and compare our processor with PicoRV32
"""
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from digits.data import crop, load
from hardware.soc import SocChip
from run_hardware import digit_program

PICTURES = 12

if __name__ == "__main__":
    model, side, unsure = digit_program()
    images, labels = load("t10k")
    pictures = crop(images[:PICTURES], side)
    scores = model.run(pictures)[0]
    order = np.sort(scores, axis=1)
    python = [str(s.argmax()) if best - second >= unsure else "?"
              for s, (second, best) in zip(scores, order[:, -2:])]
    soc = SocChip(model, unsure=unsure)
    pico = SocChip(model, "soc_pico", our_processor=False, unsure=unsure)

    with ThreadPoolExecutor(3) as pool:  # up to 3 tools at once
        fpga = "fpga" in sys.argv[1:]
        if fpga:
            fits = [pool.submit(chip.fit_on_fpga) for chip in (soc, pico)]
            pico_answer = pool.submit(pico.read, pictures[:1])
        parts = list(pool.map(soc.read, np.array_split(pictures, 2)))
        results = parts[0] + parts[1]
        print("The SoC reads digits by itself:")
        print("  SoC says:      ", *(answer for answer, _ in results))
        print("  Python chip:   ", *python)
        print("  Correct answer:", *labels[:PICTURES])
        same = [answer for answer, _ in results] == python
        print("  Same as Python:", "yes" if same else "NO")
        ticks = results[0][1]
        print(f"  From the end of the first picture to its answer: {ticks:,} ticks")
        print(f"  The processor's own program: {soc.firmware_words} instructions")
        if fpga:
            fits = [fit.result() for fit in fits]
            all_ticks = [ticks, pico_answer.result()[0][1]]
    if fpga:
        print("\nEstimate for a small FPGA (Lattice ECP5-25F):")
        print(f"  {'Whole SoC with':<22}{'our processor':>15}{'PicoRV32':>12}{'available':>12}")
        for key, label in (("TRELLIS_COMB", "Logic"), ("TRELLIS_FF", "Storage bits"),
                           ("DP16KD", "Memory blocks"), ("MULT18X18D", "Multipliers")):
            ours, theirs = (used[key] for _, used in fits)
            print(f"  {label:<22}{ours['used']:>15,}{theirs['used']:>12,}{ours['available']:>12,}")
        print(f"  {'Ticks for an answer':<22}{all_ticks[0]:>15,}{all_ticks[1]:>12,}")
        print(f"  {'Top speed (MHz)':<22}{fits[0][0]:>15.0f}{fits[1][0]:>12.0f}")
        print(f"  {'Answer time (ms)':<22}{all_ticks[0] / fits[0][0] / 1000:>15.2f}"
              f"{all_ticks[1] / fits[1][0] / 1000:>12.2f}")
