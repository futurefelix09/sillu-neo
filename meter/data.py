"""Gives out the water meter pictures made by meter/prepare.py."""
from pathlib import Path

import numpy as np

FILE = Path(__file__).parent.parent / "data" / "meter" / "windows.npz"
FULL = Path(__file__).parent.parent / "data" / "meter_full" / "wheels.npz"
ANSWERS = FULL.with_name("answers.npz")
WHITE = 4  # in the whole photos, the first 4 of the 8 wheels are black on white
WIDE, TALL = 10, 18  # the picture the chip gets
PIXELS = WIDE * TALL
CLEAR = 0.2  # a wheel this close to a digit (in digits) shows it clearly

# Photos taken minutes apart look almost the same, so the split is by whole days.
# A random split would put near-copies of the test photos into the training.
TEST_FROM = "2026-05-15"
PRACTICE_DAYS = ("2026-04-24", "2026-04-30", "2026-05-05", "2026-05-09", "2026-05-13")


def load(kind):
    """kind is "train", "practice" or "test". Returns (windows, positions).
    Position 3.5 means the wheel stopped half-way between 3 and 4."""
    if not FILE.exists():
        raise SystemExit("First run: python -I meter/prepare.py")
    saved = np.load(FILE)
    # The fast session was filmed on one day. It is only used for training.
    pick = days(saved["day"], kind) & (~saved["fast_session"] | (kind == "train"))
    return saved["windows"][pick], saved["position"][pick]


def days(day, kind):
    """Which photos belong to this kind?"""
    test, practice = day >= TEST_FROM, np.isin(day, PRACTICE_DAYS)
    return {"test": test, "practice": practice, "train": ~test & ~practice}[kind]


def load_full(kind):
    """Whole photos. Returns a dictionary, see meter/prepare_full.py."""
    if not FULL.exists():
        raise SystemExit("First run: python -I meter/prepare_full.py")
    saved = dict(np.load(FULL))
    pick = days(np.array([t[:10] for t in saved["time"]]), kind)
    return {name: values[pick] for name, values in saved.items()}


def load_white(kind):
    """The white wheels of whole photos, for training. Returns (windows, positions).
    label_full.py explains where the answers come from. Never use it for testing."""
    full, number = load_full(kind), np.load(ANSWERS)["number"]
    number = number[days(np.array([t[:10] for t in np.load(FULL)["time"]]), kind)]
    known = number >= 0
    digits = number[known, None] // 10 ** np.arange(7, 7 - WHITE, -1) % 10
    windows = full["windows"][known, :WHITE]
    return windows.reshape(-1, *windows.shape[2:]), digits.reshape(-1).astype(np.float32)


def to_pixels(windows, right=0, down=0):
    """Shrink windows to 10x18 pixels of 0..127, where the black wheel becomes 0."""
    part = windows[:, 4 + down:40 + down, 4 + right:24 + right].astype(np.float32)
    small = part.reshape(-1, TALL, 2, WIDE, 2).mean(axis=(2, 4)).reshape(-1, PIXELS)
    dark, bright = np.percentile(small, (40, 97), axis=1)[:, :, None]
    dark = dark + 0.15 * (bright - dark)
    return np.clip((small - dark) / np.maximum(bright - dark, 1) * 127, 0, 127).astype(np.int8)


def score(guesses, positions, sure=None):
    """How good are the answers? Percentages, for clear and for half-turned digits."""
    sure = np.ones(len(guesses), bool) if sure is None else sure
    gap = abs((guesses - positions + 5) % 10 - 5)  # 9.9 is close to 0
    clear = abs(positions - np.round(positions)) <= CLEAR
    result = {}
    for name, group, right in (("clear", clear, gap <= 0.5), ("turned", ~clear, gap < 1)):
        result[name] = {"photos": int(group.sum()), "right": 100 * right[group].mean(),
                        "wrong": int((~right & group).sum()),
                        "answered": 100 * sure[group].mean(),
                        "wrong_when_sure": int((~right & group & sure).sum())}
    return result


def shares(positions):
    """3.25 becomes 75% digit 3 and 25% digit 4."""
    first = np.floor(positions).astype(int) % 10
    part = positions - np.floor(positions)
    result = np.zeros((len(positions), 10), dtype=np.float32)
    row = np.arange(len(positions))
    result[row, first], result[row, (first + 1) % 10] = 1 - part, part
    return result


def balanced_pick(positions, rng, count):
    """Choose training pictures so that all wheel positions come equally often."""
    place = (positions * 4).astype(int)  # quarters of a digit
    groups = [np.flatnonzero(place == p) for p in np.unique(place)]
    return np.array([rng.choice(groups[g]) for g in rng.integers(0, len(groups), count)])
