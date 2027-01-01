"""Sillu Neo sees and draws. The computer sends it handwritten digits over one wire. The
chip reads each digit with AI, then draws that many spinning cubes, all by itself.
If it is not sure about a digit, it says "?" and shows a red screen.

    python run_t2.py         the demo, saved as pictures/t2_demo.gif
    python run_t2.py fpga    also check that the whole chip fits on an FPGA (some minutes)
"""
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

from digits.data import crop, load
from digits.image_model import fold
from draw_3d import FOLDER
from graphics.gpu import CLOCK_MHZ, to_rgb
from hardware.soc_t2 import T2Chip, python_picture
from run_images import image_program

WANTED = [3, 1, 7, 2, 9]     # digits to show, then one that the chip is unsure about
FRAMES = 24
SMALL = (112, 84), 4         # picture size and painters that fit on the small FPGA


if __name__ == "__main__":
    model, side, unsure = image_program()
    images, labels = load("t10k")
    pictures = crop(images[:1000], side)
    scores = np.sort(model.scores(fold(pictures, side)), axis=1)
    close = scores[:, -1] - scores[:, -2] < unsure
    chosen = [int(np.flatnonzero((labels[:1000] == d) & ~close)[0]) for d in WANTED]
    chosen.append(int(np.flatnonzero(close)[0]))
    chip = T2Chip(model, "t2_demo", ticks_per_bit=8, unsure=unsure, frames=FRAMES)

    with ThreadPoolExecutor(3) as pool:
        parts = list(pool.map(lambda c: chip.read(pictures[c]), np.array_split(chosen, 3)))
    results = [r for part in parts for r in part]
    FOLDER.mkdir(exist_ok=True)
    film, wrong = [], 0
    print("Digit  Chip says  Time to answer  Time to draw one picture  Pixels different from Python")
    for i, r in zip(chosen, results):
        note = Image.fromarray(images[i]).resize((140, 140), Image.Resampling.NEAREST)
        different = 0
        for frame, (depth, colour) in enumerate(r["pictures"]):
            check = python_picture(r["answer"], frame, FRAMES, chip.size, chip.painters)
            different += int(((colour != check.colour) | (depth != check.depth)).sum())
            drawn = Image.fromarray(to_rgb(colour)).resize((640, 480), Image.Resampling.NEAREST)
            picture = Image.new("RGB", (820, 480))  # what it saw, then what it drew
            picture.paste(note, (20, 170))
            picture.paste(drawn, (180, 0))
            film.append(picture)
        wrong += different
        draw = np.mean(r["draw_ticks"])
        print(f"{labels[i]:>5}{r['answer']:>11}{r['ticks'] / CLOCK_MHZ / 1000:>13.2f} ms"
              f"{draw / CLOCK_MHZ / 1000:>23.2f} ms{different:>31}")
    film[0].save(FOLDER / "t2_demo.gif", save_all=True, append_images=film[1:], duration=70, loop=0)
    print(f"\nTimes are for {CLOCK_MHZ} MHz, an estimate. Saved in {FOLDER / 't2_demo.gif'}")
    if wrong:
        sys.exit("The chip and Python do not agree!")

    if "fpga" in sys.argv[1:]:
        small = T2Chip(model, "t2_small", unsure=unsure, size=SMALL[0], painters=SMALL[1])
        with ThreadPoolExecutor(2) as pool:
            jobs = [pool.submit(chip.fit_on_fpga, "45k"), pool.submit(small.fit_on_fpga, "25k")]
            fits = [job.result() for job in jobs]
        names = [f"{c.size[0]}x{c.size[1]}, {c.painters} painters" for c in (chip, small)]
        print(f"\n{'Estimate for an FPGA':<22}{names[0]:>24}{names[1]:>24}")
        print(f"{'':<22}{'ECP5-45F':>24}{'ECP5-25F (small)':>24}")
        for key, label in (("TRELLIS_COMB", "Logic"), ("TRELLIS_FF", "Storage bits"),
                           ("DP16KD", "Memory blocks"), ("MULT18X18D", "Multipliers")):
            cells = [f"{u[key]['used']:,} of {u[key]['available']:,}" for _, u in fits]
            print(f"{label:<22}{cells[0]:>24}{cells[1]:>24}")
        print(f"{'Top speed (MHz)':<22}{fits[0][0]:>24.0f}{fits[1][0]:>24.0f}")
