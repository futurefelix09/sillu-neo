"""Reads all the wheels of a meter together, as one whole number.

A wheel only turns while the wheel to its right goes from 9 to 0, and then both
turn together. So we read from right to left: each wheel tells us how far the
next one should have turned, and we pick the digit that fits that best.

hardware/firmware_meter.txt does exactly the same on the chip.
"""
import numpy as np

from .data import load

WHEELS = 5
# Chosen on the practice days. A wheel 80% of the way to 8 already looks like an 8,
# but it still counts as 7. So the last wheel must be almost there (97%).
LAST_WHEEL_LIMITS = (1 / 8, 3 / 8, 5 / 8, 0.97)
UNSURE_STEPS = 3  # say "?" if the best digit does not win by this much


def best_digit(scores, quarters):
    """Which digit fits, if the wheel has turned this many quarters (0 to 3) past it?
    scores: one row of 10 per wheel. Returns (digit, how clearly it wins)."""
    after = np.roll(scores, -1, axis=1)  # the score of the digit that comes next
    fit = 4 * scores + quarters[:, None] * (after - scores)
    order = np.sort(fit, axis=1)
    return fit.argmax(axis=1), order[:, -1] - order[:, -2]


def read_numbers(scores, limits, unsure):
    """scores: (numbers, wheels, 10), left to right. For limits and unsure, see settings.
    Returns (digits, sure), one per wheel."""
    scores = scores.astype(np.int64)
    count, wheels, _ = scores.shape
    digits, sure = np.zeros((count, wheels), int), np.zeros((count, wheels), bool)
    row = np.arange(count)

    # The last wheel turns all the time. Find the two digits it is between, and
    # how far it is: 0 to 4 quarters. After 4 quarters it simply shows the next digit.
    last = scores[:, -1]
    first, _ = best_digit(last, np.full(count, 2))
    lead = last[row, first] - last[row, (first + 1) % 10]
    quarters = sum((lead < limit).astype(int) for limit in limits)
    quarters[quarters == 4] = 0

    for wheel in reversed(range(wheels)):
        digits[:, wheel], margin = best_digit(scores[:, wheel], quarters)
        sure[:, wheel] = margin >= unsure
        quarters = np.where(digits[:, wheel] == 9, quarters, 0)
    return digits, sure


def settings(model, layers, pixels):
    """Returns (limits, unsure) in the chip's own points.
    limits: how far a digit leads the next one when the wheel is on its way."""
    # How many points on the chip are worth 1.0 in the normal model?
    x = pixels.astype(np.float32) / 127
    for i, (w, _) in enumerate(layers):
        x = x @ w if i == len(layers) - 1 else np.maximum(x @ w, 0)
    chip = model.run(pixels)[0].astype(float)
    step = float((chip * x).sum() / (x * x).sum())
    limits = [int(round(step * np.log((1 - part) / part))) for part in LAST_WHEEL_LIMITS]
    return limits, int(round(step * UNSURE_STEPS))


def build_numbers(kind, count, rng, turning=0.5, wheels=WHEELS):
    """Puts photos of single wheels together into whole meters.
    turning: the share of numbers with the last wheel between 9 and 0 (the hard ones).
    Returns (photo numbers in load(kind), true values such as 4827.5)."""
    positions = load(kind)[1]
    rows, values = [], []
    while len(rows) < count:
        end = rng.uniform(9, 10) if rng.random() < turning else rng.uniform(0, 9)
        digits = rng.integers(0, 10, wheels - 1)
        digits[rng.random(wheels - 1) < 0.2] = 9  # more long chains, such as 09998
        row, turned = [], end - 9
        wanted = [(end, 0.05, 0.05)]
        for digit in digits[::-1]:
            # Real parked wheels sit about 0.1 past their digit. Real turning wheels
            # follow the last wheel, give or take about 0.15.
            wanted.append((digit + turned, 0.15, 0.15) if turned > 0 else (digit, 0.1, 0.2))
            if digit != 9:
                turned = -1
        for place, before, after in wanted:
            far = (positions - place + 5) % 10 - 5
            fits = np.flatnonzero((far >= -before) & (far <= after))
            if not len(fits):
                break
            row.append(rng.choice(fits))
        else:
            rows.append(row[::-1])
            values.append(int("".join(map(str, digits))) * 10 + end)
    return np.array(rows), np.array(values)


def check_numbers(digits, sure, values):
    """Right means: the last wheel may be read up to 0.15 too early or too late.
    Returns (right, answered). A number is only answered if every wheel is sure."""
    size = 10 ** digits.shape[1]
    number = digits @ (10 ** np.arange(digits.shape[1])[::-1])
    right = np.zeros(len(values), bool)
    for slip in (-0.15, 0, 0.15):
        right |= number == np.floor(values + slip).astype(int) % size
    return right, sure.all(axis=1)
