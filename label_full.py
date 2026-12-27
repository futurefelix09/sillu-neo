"""Works out the first four digits of the earlier whole-meter photos, once.

These digits are only used to train on the white wheels, never for the final test.
The photo owner's own answers are not used: before 9 May their radio clock and
camera clock differ, which makes many of them wrong.

The radio gives the number at almost the right time. Our reader gives the last four
digits (the black wheels). Only one full number fits both.
"""
import numpy as np

from meter.data import ANSWERS, FULL, TEST_FROM, WHITE, load, to_pixels
from meter.number import read_numbers, settings
from run_meter import meter_reader

if __name__ == "__main__":
    model, layers, _ = meter_reader()
    limits, unsure = settings(model, layers, to_pixels(load("train")[0][:2000]))
    saved = np.load(FULL)
    windows, low = saved["windows"][:, WHITE:], saved["radio_low"]
    scores = model.run(to_pixels(windows.reshape(-1, *windows.shape[2:])))[0]
    digits, sure = read_numbers(scores.reshape(len(windows), -1, 10), limits, unsure)
    end = digits @ [1000, 100, 10, 1]
    later = (end - low + 5000) % 10000 - 5000  # how far the photo is ahead of the radio
    number = low + later
    early = np.array([t[:10] for t in saved["time"]]) < TEST_FROM
    usable = (early & sure.all(axis=1) & (saved["seen"] >= 7) & (later > -300) & (later < 3500)
              & (end > 50) & (end < 9900))  # the white wheels are not turning
    np.savez(ANSWERS, number=np.where(usable, number, -1))
    print(f"{usable.sum()} of {early.sum()} earlier photos can be used")
