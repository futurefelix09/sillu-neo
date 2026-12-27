import unittest

import numpy as np

from chip import Machine, Report, assemble, energy_nj
from chip.grid import Grid


class DigitTests(unittest.TestCase):
    def test_fast_mode_matches_tick_by_tick(self):
        rng = np.random.default_rng(4)
        for _ in range(200):
            rows, cols = rng.integers(1, 6, 2)
            depth = int(rng.integers(1, 12))
            # A small range gives plenty of zeros.
            a = rng.integers(-2, 3, (rows, depth), dtype=np.int8)
            b = rng.integers(-2, 3, (depth, cols), dtype=np.int8)
            slow, fast = Grid(5).multiply(a, b), Grid(5).multiply_fast(a, b)
            np.testing.assert_array_equal(slow[0], fast[0])
            self.assertEqual(slow[1:], fast[1:])

    def test_fast_mode_is_exact_at_the_extremes(self):
        for depth in (1023, 1024, 1025, 3000):
            for x, y in ((-128, -128), (-128, 127), (127, 127)):
                a = np.full((2, depth), x, dtype=np.int8)
                b = np.full((depth, 2), y, dtype=np.int8)
                a[0, 0] = 1  # makes one row odd, so rounding would show
                totals = Grid(2).multiply_fast(a, b)[0]
                np.testing.assert_array_equal(totals, a.astype(int) @ b.astype(int))

    def test_save8_rounds_shrinks_and_clips(self):
        # 1x1 grid: totals 10, 9, -50 and 16129, each divided by 4.
        for x, y, expected in ((5, 2, 3), (9, 1, 2), (-50, 1, 0), (127, 127, 127)):
            machine = Machine(grid_size=1)
            machine.write(0, np.array([x, y], dtype=np.int8))
            machine.run(assemble("SHIFT 2\nSET r1, 0\nSET r2, 1\nSET r3, 2\n"
                                 "LOADA r1, 1\nLOADB r2, 1\nMUL\nSAVE8 r3, 1\nSTOP"))
            self.assertEqual(machine.read(2, (1,), np.int8)[0], expected)

    def test_energy_by_hand(self):
        r = Report(4, 10, 6, multiplications=1000, bytes_loaded=600, bytes_saved=200,
                   command_ticks=100, zero_multiplications=400)
        e = energy_nj(r, memory_bytes=32768, input_bytes=100)
        self.assertAlmostEqual(e["calculating"], 0.18)       # 600 x 0.3 pJ
        self.assertAlmostEqual(e["moving data"], 2.0)        # 800 x 2.5 pJ
        self.assertAlmostEqual(e["images arriving"], 16.5)   # 100 x (162.5 + 2.5)
        self.assertAlmostEqual(e["commands"], 0.5)           # 100 x 5 pJ
        e = energy_nj(r, 32768, 100, on_chip=False, skip_zeros=False)
        self.assertAlmostEqual(e["calculating"], 0.3)
        self.assertAlmostEqual(e["moving data"], 130)        # 800 x 162.5 pJ
        self.assertEqual(e["images arriving"], 0)


if __name__ == "__main__":
    unittest.main()
