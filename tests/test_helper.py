"""Checks the helper for language models: circuits that do exactly what Python says, on the same tick."""
import unittest
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from chip import helper
from chip.engine import Engine, assemble
from chip.helper import JOBS
from chip.ram import Ram
from hardware.verilog import TOOLS
from tests.test_fast_engine import circuits

JOBS_IN_A_PROGRAM, ROOM = 24, 2048     # bytes for each job: inputs, more inputs, answers
MORE, ANSWERS, EXTRA = 704, 1392, 1984
SIZE = JOBS_IN_A_PROGRAM * ROOM


def numbers_like(rng, bits, count):
    """Whole numbers of all sizes up to so many bits, and sometimes the biggest ones."""
    size = rng.integers(1, bits, count) if rng.random() < 0.5 else np.full(count, rng.integers(1, bits))
    result = np.array([rng.integers(-(2**int(b)), 2**int(b)) for b in size])
    edge = rng.random(count) < 0.05
    result[edge] = rng.choice([2 ** (bits - 1) - 1, -(2 ** (bits - 1)), 0, 1, -1], edge.sum())
    return result.astype(np.int32)


def job(rng, name, base, data, word):
    """Commands for one random job, and what it needs in the memory."""
    count = 4 * int(rng.integers(1, 34))
    r1, r2, r3 = (base + place + 16 * int(rng.integers(0, 4)) for place in (0, MORE, ANSWERS))
    before = ""
    m, s, flag = int(rng.integers(0, 2**16 + 1)), int(rng.integers(0, 36)), ""

    def put(place, numbers):
        data[place:place + numbers.nbytes] = numbers.view(np.uint8)
    if name in ("LENGTH", "GLOW", "FIT", "WIDE", "ADD", "GATE"):
        put(r1, numbers_like(rng, 18 if name in ("LENGTH", "GATE") else 32, count))
        put(r2, numbers_like(rng, 32 if name == "ADD" else 24, count))
        if name == "LENGTH" and rng.random() < 0.3:
            put(r1, np.full(count, -2**17, np.int32))       # the biggest squares
    if name == "ADD":
        put(r3, numbers_like(rng, 18, count))
    if name in ("WIDE", "GLOW", "GATE"):
        s = int(rng.integers(16, 36))       # the answer must fit in 32 bits
    if name in ("FIT", "ADD"):
        flag = str(rng.choice(["", ", ratio", ", fitting"]))
        if flag:                            # leaves a ratio, and how much a byte needs
            put(base + EXTRA, numbers_like(rng, 18, 8))
            put(base + EXTRA + 32, numbers_like(rng, 24, 8))
            before = (f"SCALE 0, 20\nSET r1, {base + EXTRA}\nSET r2, {base + EXTRA + 32}\nSET r3, {base + EXTRA}\n"
                      "VEC LENGTH, 8\nVEC GATE, 8\n")
    if name == "TURN":
        put(r1, numbers_like(rng, 19, count))
        angle = rng.uniform(0, 7, count // 2)
        put(r2, np.rint(np.stack([np.cos(angle), np.sin(angle)], axis=1).reshape(-1) * 2**14).astype(np.int16))
        s = int(rng.integers(10, 30))
    if name == "SHARES":
        count, r1, r3 = 256, base, base + 1024
        put(r1, numbers_like(rng, int(rng.integers(6, 21)), 256))
        # Rubbish for words that do not exist yet: too good, or just as good as the best.
        best = int(data[base:base + 4 * (word + 1)].view("<i4").max())
        put(r1 + 4 * (word + 1), np.full(255 - word, 2**30 if rng.random() < 0.5 else best, np.int32))
        m, s = int(rng.integers(2**15, 2**16)), int(rng.integers(8, 24))
    if name in ("KEY", "VALUE"):
        r2, count = 64 * int(rng.integers(0, 8)), 16 * int(rng.integers(1, 5))
        look = ("SET r3, {}\nSCORE 1, {}, 256, some_answers".format(base + 1024, count) if name == "KEY"
                else "SET r3, {}\nSCORE 1, 256, {}, some_inputs".format(base + 1024, count))
        r1, flag = base, f"\nSET r1, {base}\n{look}"
    if name == "BEST":
        count = max(count, 8)
        put(r1, numbers_like(rng, 32, count) if rng.random() < 0.5 else rng.integers(-3, 4, count).astype(np.int32))
        flag = ", first\nVEC BEST, 8" if rng.random() < 0.5 else ", first"
    return f"{before}SCALE {m}, {s}\nSET r1, {r1}\nSET r2, {r2}\nSET r3, {r3}\nVEC {name}, {count}{flag}\n"


class HelperTests(unittest.TestCase):
    def test_one_over(self):
        rng = np.random.default_rng(1)
        for bits, root in ((16, False), (46, True)):
            for total in [1, 2, 3, 2**bits - 1, *(int(rng.integers(1, 2 ** int(b))) for b in rng.integers(1, bits + 1, 500))]:
                m, more = helper.one_over(total, root)
                self.assertLess(m, 2**17)
                exact = 128 / total**0.5 if root else 1 / total
                self.assertLess(abs(m * 2.0 ** (more - 31) / exact - 1), 1 / 15000)
        self.assertEqual(helper.one_over(0, True), (0, 0))
        with self.assertRaises(OverflowError):
            helper.one_over(2**46, True)

    def test_curves(self):
        x = np.arange(-60000, 60000)
        exact = 2048 * (x / 2048) / (1 + np.exp(-x / 2048))
        self.assertLess(np.abs(helper.glow(x) - exact).max(), 0.02 * 2048)
        scores = np.random.default_rng(2).integers(-3000, 3000, 200)
        exact = 127 * 2.0 ** ((scores - scores.max()) * 40000 / 2**20)
        self.assertLess(np.abs(helper.shares(scores, 40000, 14)[0] - exact).max(), 1.5)

    def test_bad_commands(self):
        for text in ("VEC ADD, 6", "VEC KEY, 12", "SCALE 65537, 3", "SCALE 3, 48", "VEC FIT, 16384", "SCORE 2, 16, 16, some_inputs"):
            with self.assertRaises(ValueError):
                assemble(text, 16)
        for text in ("VEC ADD, 16", "SCALE 1, 1", "SCORE 1, 16, 16, some_answers"):
            with self.assertRaises(ValueError):
                assemble(text, 4)

    @unittest.skipUnless(TOOLS.exists(), "needs OSS CAD Suite")
    def test_circuits(self):
        """Every job many times, with all sizes of numbers. One program also runs as Yosys reads the circuits."""
        def check(seed):
            rng = np.random.default_rng(seed)
            data, weights = rng.integers(0, 256, SIZE, dtype=np.uint8), rng.integers(0, 256, 32768, dtype=np.uint8)
            weights.reshape(-1, 64)[::17] = 0       # some biases
            text, places = "", {}
            for number in range(JOBS_IN_A_PROGRAM):
                name, word = list(JOBS)[(number + seed) % len(JOBS)], int(rng.choice([0, 3, 4, 15, 16, 255, *rng.integers(0, 256, 6)]))
                places[number] = name
                text += f"SET r5, {word}\n{job(rng, name, number * ROOM, data, word)}"
            ram, program = Ram(1), assemble(text + "STOP", 16)
            engine = Engine(SIZE, weights.copy(), 16, ram)
            engine.write(0, data)
            (memory, ticks, error), = circuits(program, data, weights, 1, seed == 0, 16, (ram, 0, 1024))
            report = engine.run(program)
            wrong = np.unique(np.flatnonzero(memory != engine.data) // ROOM)
            self.assertEqual([(seed, int(w), places[w]) for w in wrong], [])
            self.assertFalse(error)
            self.assertEqual(ticks, report.total_ticks)
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(check, range(24)))


if __name__ == "__main__":
    unittest.main()
