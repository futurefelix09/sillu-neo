"""Spoils meter pictures on purpose.

damage_batch is for training: a random mix of problems.
TESTS is for checking: one problem at a time. The last group is never used in training.
"""
import numpy as np
from scipy.ndimage import gaussian_filter, rotate

HIGH, WIDE = 44, 28  # size of the windows from prepare.py
Y, X = np.mgrid[:HIGH, :WIDE].astype(np.float32)


def damage_batch(windows, rng, bigger=0.0):
    """windows: decimals 0..255. Every picture gets its own mix of problems.
    bigger: this share is also enlarged, because some meters have bigger digits."""
    n = len(windows)
    flat = windows.reshape(-1)

    def pick(low, high, chance=1.0):
        on = rng.random((n, 1, 1)) < chance
        return (rng.uniform(low, high, (n, 1, 1)) * on).astype(np.float32)

    # Tilt, size and place: look up where each new pixel comes from.
    turn = np.radians(pick(-12, 12, 0.6))
    size = 1 + pick(-0.08, 0.08) - pick(0.1, 0.3, bigger)
    y, x = Y - (HIGH - 1) / 2, X - (WIDE - 1) / 2
    px = size * (np.cos(turn) * x + np.sin(turn) * y) + (WIDE - 1) / 2 + pick(-3, 3)
    py = size * (np.cos(turn) * y - np.sin(turn) * x) + (HIGH - 1) / 2 + pick(-3, 3)
    px, py = np.clip(px, 0, WIDE - 1.01), np.clip(py, 0, HIGH - 1.01)
    left, top = px.astype(np.int32), py.astype(np.int32)
    px, py = px - left, py - top
    place = np.arange(n)[:, None, None] * HIGH * WIDE + top * WIDE + left
    out = ((flat[place] * (1 - px) + flat[place + 1] * px) * (1 - py)
           + (flat[place + WIDE] * (1 - px) + flat[place + WIDE + 1] * px) * py)

    blurred = rng.random() < 0.4
    if blurred:  # the same blur for the whole batch, because that is much faster
        out = gaussian_filter(out, (0, *[rng.uniform(0.5, 2.5)] * 2))

    for _ in range(2):  # dirt: soft-edged blobs of one grey colour
        far = (((Y - pick(2, 42)) / pick(2, 6)) ** 2 + ((X - pick(4, 24)) / pick(2, 6)) ** 2)
        cover = np.clip(3 - 2 * far, 0, 1) * (rng.random((n, 1, 1)) < 0.2)
        out = out * (1 - cover) + pick(20, 200) * cover

    out = out * (1 + pick(-0.3, 0.3)) + pick(-0.8, 0.8) * (X - WIDE / 2) + pick(-0.6, 0.6) * (Y - HIGH / 2)
    for _ in range(2):  # glare: round bright spots
        far = (((Y - pick(2, 42)) / pick(2, 7)) ** 2 + ((X - pick(2, 26)) / pick(2, 7)) ** 2)
        out = out + pick(40, 260, 0.3) * np.exp(-far / 2)
    out = out + pick(0, 25) * rng.standard_normal(out.shape, dtype=np.float32)
    return np.clip(out, 0, 255)


def _tilt(w, rng, degrees):
    out = w.copy()
    for start, angle in ((0, degrees), (1, -degrees)):  # every other picture the other way
        out[start::2] = rotate(w[start::2], angle, axes=(1, 2), reshape=False, mode="nearest", order=1)
    return out


def _dirt(w, rng):
    out = w.copy()
    for picture in out:
        y, x = rng.integers(4, 34), rng.integers(4, 18)
        picture[y:y + 7, x:x + 7] = 60
    return out


def _glare(w, rng):
    y, x = rng.uniform(8, 36, (len(w), 1, 1)), rng.uniform(6, 22, (len(w), 1, 1))
    return w + 200 * np.exp(-((Y - y) ** 2 + (X - x) ** 2) / (2 * 4 ** 2))


def _stripe(w, rng):
    angle, middle = rng.uniform(0, np.pi, (len(w), 1, 1)), rng.uniform(-8, 8, (len(w), 1, 1))
    far = np.cos(angle) * (X - 14) + np.sin(angle) * (Y - 22) - middle
    return w + 160 * (abs(far) < 2.5)


def _shadow(w, rng):
    edge = rng.uniform(8, 20, (len(w), 1, 1))
    return w * np.where(X < edge, 0.45, 1)


def _drops(w, rng):
    out = w.copy()
    for picture in out:  # water drops: small places that look blurred and brighter
        soft = gaussian_filter(picture, 3) + 30
        for _ in range(3):
            y, x, r = rng.uniform(6, 38), rng.uniform(4, 24), rng.uniform(3, 5)
            inside = (Y - y) ** 2 + (X - x) ** 2 < r * r
            picture[inside] = soft[inside]
    return out


TESTS = {  # name: (how, was this kind of problem in the training?)
    "As they are": (lambda w, rng: w, True),
    "Tilted 6 degrees": (lambda w, rng: _tilt(w, rng, 6), True),
    "Tilted 10 degrees": (lambda w, rng: _tilt(w, rng, 10), True),
    "Light blur": (lambda w, rng: gaussian_filter(w, (0, 1.5, 1.5)), True),
    "Strong blur": (lambda w, rng: gaussian_filter(w, (0, 2.5, 2.5)), True),
    "Camera noise": (lambda w, rng: w + rng.normal(0, 40, w.shape), True),
    "Dirt patch": (_dirt, True),
    "Glare spot": (_glare, True),
    "Stripe of light": (_stripe, False),
    "Shadow on one side": (_shadow, False),
    "Water drops": (_drops, False),
}


def spoil(windows, name):
    """The test pictures for one problem. Always the same ones."""
    rng = np.random.default_rng(list(TESTS).index(name))
    return np.clip(TESTS[name][0](windows.astype(np.float32), rng), 0, 255)
