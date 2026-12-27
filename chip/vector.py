"""The vector unit: does the maths that the grid of calculators cannot.

It works on n rows of 32-bit decimals (one row per story), with n lanes.
Registers have fixed meanings here:

    r1, r2, r4 = where to read    r3 = where to write
    r5 = number of attention heads    r7 = position of the word being read

A "packed block" is n rows of 8-bit numbers, then n decimals: the scale of each
row. An 8-bit number times its scale is roughly the original number.
"""
import numpy as np

JOBS = ["NORM", "PACK", "KEEP", "UNPACK", "PLUS", "GATE", "ROTATE", "ATTEND",
        "CLEAR", "BEST"]
BEST_COUNT = 64  # how many likely next words the chip keeps for each story
HARD = 10  # assumed cost of exp, divide or square root, in multiply-adds
FLOAT = np.float32


def packed_bytes(n, width):
    return n * width + 4 * n


def best_bytes(n):
    return 4 + 8 * n * BEST_COUNT


def read_best(machine, address):
    """Returns (word numbers, scores), one row per story, best first."""
    shape = (machine.grid.size, BEST_COUNT)
    words = machine.read(address + 4, shape)
    return words, machine.read(address + 4 + words.nbytes, shape, FLOAT)


def run_job(machine, memory, job, width, registers):
    """Do one job. Returns how many multiply-adds it took."""
    n = machine.grid.size
    _, r1, r2, r3, r4, heads, _, position = registers
    cells = n * width

    def load(address, shape, kind=FLOAT):
        array = machine.read(address, shape, kind)
        memory.load(array.nbytes, machine.is_outside(address))
        return array

    def save(address, array):
        machine.write(address, array)
        memory.save(array.nbytes, machine.is_outside(address))

    if job == "NORM":  # keep the numbers in each row at a steady size
        x, gain = load(r1, (n, width)), load(r2, (width,))
        size = np.sqrt((x * x).mean(axis=1, keepdims=True) + FLOAT(1e-5))
        save(r3, x / size * gain)
        return 3 * cells + 2 * HARD * n

    if job in ("PACK", "KEEP"):  # shrink to 8 bits; KEEP stores it for later words
        x = load(r1, (n, width))
        scale = np.abs(x).max(axis=1) / FLOAT(127)
        scale[scale == 0] = 1
        if job == "KEEP":
            r3 += position * packed_bytes(n, width)
        save(r3, np.rint(x / scale[:, None]).astype(np.int8))
        save(r3 + cells, scale)
        return 2 * cells + HARD * n

    if job == "UNPACK":  # grid totals back to decimals, in the same place
        totals = load(r3, (n, width), np.int32)
        columns, rows = load(r2, (width,)), load(r4, (n,))
        save(r3, totals.astype(FLOAT) * columns * rows[:, None])
        return 2 * cells

    if job == "PLUS":
        save(r3, load(r3, (n, width)) + load(r1, (n, width)))
        return cells

    if job == "GATE":  # the "SwiGLU" step
        a, b = load(r1, (n, width)), load(r2, (n, width))
        save(r3, a / (1 + np.exp(-a)) * b)
        return (2 * HARD + 2) * cells

    if job == "CLEAR":  # start a new list of best words at r1
        machine.write(r1, np.zeros(1, dtype=np.int32))  # words seen so far
        machine.write(r1 + 4, np.zeros((n, BEST_COUNT), dtype=np.int32))
        machine.write(r1 + 4 + 4 * n * BEST_COUNT,
                      np.full((n, BEST_COUNT), -np.inf, dtype=FLOAT))
        memory.save(best_bytes(n), machine.is_outside(r1))
        return 0

    if job == "BEST":  # score the next group of words and keep only the best
        totals = load(r3, (n, width), np.int32)
        columns, rows = load(r2, (width,)), load(r4, (n,))
        scores = totals.astype(FLOAT) * columns * rows[:, None]
        seen = int(machine.read(r1, (1,))[0])
        words, best = read_best(machine, r1)
        # The hardware compares with the worst word on the list, and only
        # touches the list when a new word is better.
        added = int((scores > best[:, -1:]).sum())
        if added:
            words = np.hstack([words, np.tile(np.arange(seen, seen + width), (n, 1))])
            best = np.hstack([best, scores])
            order = np.argsort(-best, axis=1, kind="stable")[:, :BEST_COUNT]
            machine.write(r1 + 4, np.take_along_axis(words, order, 1).astype(np.int32))
            machine.write(r1 + 4 + 4 * n * BEST_COUNT, np.take_along_axis(best, order, 1))
        machine.write(r1, np.array([seen + width], dtype=np.int32))
        memory.save(4 + 8 * added, machine.is_outside(r1))
        return 3 * cells

    if heads < 1 or width % heads:
        raise ValueError("r5 must hold a number of heads that divides the width")
    head = width // heads

    if job == "ROTATE":  # mark each word with its position ("RoPE")
        turn = load(r2 + position * head * 4, (head,))
        x = load(r3, (n, width)).reshape(n, heads, head // 2, 2)
        cos, sin = turn[0::2], turn[1::2]
        out = np.empty_like(x)
        out[..., 0] = x[..., 0] * cos - x[..., 1] * sin
        out[..., 1] = x[..., 0] * sin + x[..., 1] * cos
        save(r3, out)
        return 2 * cells

    # ATTEND: look back at every earlier word and mix in the useful ones.
    words = position + 1
    query = load(r1, (n, width)).reshape(n, heads, head)

    def look_back(address):
        raw = load(address, (words, packed_bytes(n, width)), np.uint8)
        scale = np.ascontiguousarray(raw[:, cells:]).view(FLOAT)
        small = raw[:, :cells].view(np.int8).reshape(words, n, heads, head)
        return small * scale[:, :, None, None]

    keys, values = look_back(r2), look_back(r4)
    match = np.einsum("nhd,wnhd->nhw", query, keys) / FLOAT(head**0.5)
    share = np.exp(match - match.max(axis=2, keepdims=True))
    share /= share.sum(axis=2, keepdims=True)
    save(r3, np.einsum("nhw,wnhd->nhd", share, values))
    return 2 * words * cells + words * n * heads * (HARD + 2)
