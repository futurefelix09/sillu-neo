"""The helper of Sillu Neo: all that a language model needs besides multiplying by weights.

It works on 4 numbers at a time, of 32 bits each, and has 4 multipliers. There are no decimals,
only whole numbers, a factor and a shift. A command says which job and how many numbers:

    SCALE m, s              for the next jobs: "scaled" means  number * m / 2^s, rounded
    VEC ADD, count          numbers at r3 grow by the scaled numbers at r1
    VEC LENGTH, count       how long is the arrow at r1? It remembers 1 / length as the "ratio"
    VEC FIT, count          numbers at r1, scaled, to bytes at r3 (-128 to 127)
    VEC WIDE, count         the same, but they keep 32 bits
    VEC TURN, count         turns pairs of numbers at r1 by angles at r2 (cos and sin, 16 bits each), to bytes at r3
    VEC SHARES, count       scores at r1 of all words so far. Each gets a share at r3: the best one
                            127, others less. It remembers 1 / (sum of shares) as the "ratio"
    VEC GLOW, count         scaled numbers of r1 go to r3. Those below 0 fade away (the SiLU curve)
    VEC GATE, count         numbers at r1 times numbers at r2, / 2^s, to r3. It remembers how much
                            they must shrink to fit in a byte ("fitting")
    VEC KEY, count          remembers bytes at r1 in the weights memory at r2, as a key of this word
    VEC VALUE, count        the same as a value of this word
    VEC BEST, count         more scores at r1. It keeps the best 8 and saves them at r3: the scores,
                            then which ones they were. With "first" it starts with a new list

    ratio                   after ADD, FIT: multiply by the ratio instead of m
    fitting                 after ADD, FIT: shrink as "fitting" says. After it, grow back

Register r5 says which word of the story this is, from 0. A LOOK or SCORE can use it too, see
engine.py. A key or value is stored just like weights, so the 64 multipliers can compare a word
with 16 earlier words at a time. That is how the chip looks back at its story.

hardware/helper.v does the same.
"""
import numpy as np

JOBS = {name: i for i, name in enumerate(
    "ADD LENGTH FIT WIDE TURN SHARES GLOW GATE KEY VALUE BEST".split())}
STORY = 256                    # words that it can remember
KEPT = 8                       # best next words
WIDE = 2**17 - 1               # x and the numbers of GLOW must fit in 18 bits
FALL = np.rint(127 * 128 * 2.0 ** (-np.arange(64) / 64)).astype(np.int64)      # 1/2 after 64 steps
_X = (np.arange(256) + 0.5) / 32
GLOW = np.rint(512 * _X / (1 + np.exp(_X))).astype(np.int64)                    # how far SiLU is below the line


def shrink(numbers, shift):
    """Divide by 2^shift and round."""
    return numbers + (np.int64(1) << shift >> 1) >> shift


def byte(numbers):
    return np.clip(numbers, -128, 127)


def one_over(total, root):
    """1 / total, or 1 / its square root, as (factor, more): factor * 2^more / 2^31. The same
    steps as in the circuits: shift until the highest bits are used, then root, then divide."""
    total = int(total)
    if total == 0:
        return 0, 0
    bits, step = (46, 2) if root else (16, 1)
    if total >> bits:
        raise OverflowError("this sum is too big")
    more = (bits - total.bit_length()) // step
    top = total << step * more
    if root:
        top, answer = top >> 14, 0
        for bit in range(15, -1, -1):
            if (answer | 1 << bit) ** 2 <= top:
                answer |= 1 << bit
        top = answer
    return 2**31 // top, more


def length(x):
    return one_over((x * x).sum(), True)


def turn(numbers, angles, shift):
    """angles: pairs of (cos, sin) * 2^14."""
    a, b = numbers[..., 0::2], numbers[..., 1::2]
    cos, sin = angles[..., 0::2], angles[..., 1::2]
    return byte(shrink(np.stack([a * cos - b * sin, a * sin + b * cos], axis=-1).reshape(numbers.shape), shift))


def shares(scores, factor, shift):
    """For all words so far. Returns (shares, their sum)."""
    fall = shrink((scores.max(axis=-1, keepdims=True) - scores) * factor, shift)
    halves = np.minimum(fall >> 6, 8)
    result = np.where(halves < 8, FALL[fall & 63] + (np.int64(64) << halves) >> 7 + halves, 0)
    return result, result.sum(axis=-1)


def glow(numbers):
    """The SiLU curve, for numbers in steps of 1/2048."""
    size = np.abs(numbers)
    dip = np.where(size >> 14 == 0, GLOW[size >> 6 & 255] << 2, 0)
    return np.clip(np.maximum(numbers, 0) - dip, -WIDE - 1, WIDE)


def fitting(numbers):
    """By how many bits these must shrink to become bytes."""
    top = np.bitwise_or.reduce(np.where(numbers < 0, ~numbers, numbers), axis=-1)
    return np.maximum(np.ceil(np.log2(top + 1.0)).astype(np.int64) - 7, 0)


class Helper:
    """Does the jobs in the memories of one team of an Engine. It remembers three things between them."""

    def __init__(self, engine, team=0):
        self.engine, self.data_at = engine, team * engine.size
        self.weights = engine.weights[team * engine.weight_bytes:][:engine.weight_bytes].view(np.int8)
        self.ratio, self.fit = (0, 0), 0
        self.scores, self.names, self.next = np.zeros(0, np.int64), np.zeros(0, np.int64), 0
        self.loaded = self.saved = self.operations = 0      # bytes, and multiplications

    def work(self, job, value, registers, scale):
        """One VEC. Returns how many ticks it needs."""
        count, first, by_ratio, by_fitting = 4 * (value & 0xFFF), value >> 14 & 1, value >> 15 & 1, value >> 16 & 1
        r1, r2, r3, word = *registers[1:4], registers[5] & 255
        name = list(JOBS)[job]
        if r1 % 16 or name not in ("LENGTH", "KEY", "VALUE") and r3 % 16 or name in ("TURN", "GATE") and r2 % 16:
            raise ValueError("a place is not on a whole row")
        rows, beats = count // 4, 2 if name in ("ADD", "TURN", "GATE") else 1
        m, s = scale
        if by_ratio:
            m, s = self.ratio[0], max(s - self.ratio[1], 0)
        if by_fitting:
            m, s = (m, max(s - self.fit, 0)) if name == "ADD" else (1, self.fit)
        if name in ("KEY", "VALUE"):
            return self._remember(name == "KEY", r1, r2, count, word)
        if name == "SHARES":
            if word >= count:
                raise ValueError("this story is too long")
            rows = word // 4 + 1
        if name == "BEST":
            return self._best(self._read(r1, count), r3, first)
        numbers = self._read(r1, word + 1 if name == "SHARES" else 4 * rows)
        if name in ("LENGTH", "GATE"):
            self._small(numbers)
        ticks = rows * beats + 10
        self.operations += 4 * rows * beats
        if name == "LENGTH":
            self.ratio = length(numbers)
            return ticks + self.ratio[1] + 1 + 33 * (self.ratio[0] > 0)
        if name == "SHARES":
            result, total = shares(numbers, m, s)
            self.ratio = one_over(total, False)
            self._write(r3, np.pad(result, (0, -len(result) % 4)).astype(np.int8))
            return 2 * ticks + self.ratio[1] + 1 + 17
        if name == "ADD":
            result = np.clip(self._small(self._read(r3, count)) + shrink(numbers * m, s), -WIDE - 1, WIDE)
        elif name == "GATE":
            result = shrink(numbers * self._read(r2, count), s)
            self.fit = int(fitting(result))
        elif name == "TURN":                # a pair of angles is one word
            if np.abs(numbers).max() >= 2**19:
                raise OverflowError("TURN needs numbers of 20 bits")
            angles = self._numbers(r2, count // 2 * 2, np.int16).astype(np.int64)
            self.loaded += angles.size * 2
            result = turn(numbers, angles[:count], s)
        else:
            result = shrink(numbers * m, s)
        if name == "GLOW":
            result = glow(result)
        if name in ("FIT", "TURN"):
            self._write(r3, byte(result).astype(np.int8))
        else:
            if np.abs(result).max() >= 2**31:
                raise OverflowError("a number needs more than 32 bits")
            self._write(r3, result.astype(np.int32))
        return ticks

    @staticmethod
    def _small(numbers):
        if numbers.min() < -WIDE - 1 or numbers.max() > WIDE:
            raise OverflowError("ADD, LENGTH and GATE need numbers of 18 bits here")
        return numbers

    def _read(self, place, count):
        self.loaded += 4 * count
        return self._numbers(place, count, np.int32).astype(np.int64)

    def _numbers(self, place, count, dtype):
        self.engine._inside(place, count * np.dtype(dtype).itemsize)
        return self.engine.read(self.data_at + place, (count,), dtype)

    def _write(self, place, numbers):
        self.saved += numbers.nbytes
        self.engine._inside(place, numbers.nbytes)
        self.engine.write(self.data_at + place, numbers)

    def _remember(self, key, r1, r2, count, word):
        numbers, weights = self._numbers(r1, count, np.int8), self.weights
        if r2 % 64:
            raise ValueError("a place is not on a whole row")
        stride = 64 * (count // 4 + 1) if key else 64 * (STORY // 4 + 1)        # to the next group of answers
        self.loaded, self.saved = self.loaded + count, self.saved + count
        for i, number in enumerate(numbers):
            if key:                         # input i of the weights, and answer "word"
                weights[r2 + word // 16 * stride + 64 * (1 + i // 4) + 16 * (i % 4) + word % 16] = number
            else:                           # input "word", and answer i
                weights[r2 + i // 16 * stride + 64 * (1 + word // 4) + 16 * (word % 4) + i % 16] = number
        return (count // 4 if key else count // 16) + 10

    def _best(self, numbers, r3, first):
        if first:
            self.scores, self.names, self.next = np.zeros(0, np.int64), np.zeros(0, np.int64), 0
        found = 0
        for number in numbers.tolist():
            if len(self.scores) < KEPT or number > self.scores[-1]:
                at = int((self.scores >= number).sum())
                self.scores = np.insert(self.scores, at, number)[:KEPT]
                self.names = np.insert(self.names, at, self.next)[:KEPT]
                found += 1
            self.next += 1
        self._write(r3, np.concatenate([np.pad(x, (0, KEPT - len(x))) for x in (self.scores, self.names)]).astype(np.int32))
        return len(numbers) // 4 + 2 + 2 * found + 5
