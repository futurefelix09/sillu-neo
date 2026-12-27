import unittest

import numpy as np

from chip import Chip


def correct_answer(a, b):
    return np.asarray(a, dtype=np.int64) @ np.asarray(b, dtype=np.int64)


class ChipTests(unittest.TestCase):
    def test_random_matrices_match_numpy(self):
        rng = np.random.default_rng(1)
        for _ in range(200):
            rows, depth, cols = rng.integers(1, 14, size=3)
            size = int(rng.integers(1, 7))
            a = rng.integers(-128, 128, (rows, depth))
            b = rng.integers(-128, 128, (depth, cols))
            answer, report = Chip(grid_size=size).multiply(a, b)
            np.testing.assert_array_equal(answer, correct_answer(a, b))
            self.assertEqual(report.multiplications, rows * depth * cols)

    def test_extreme_values(self):
        for x in (-128, 127):
            for y in (-128, 127):
                a, b = np.full((5, 300), x), np.full((300, 5), y)
                answer, _ = Chip().multiply(a, b)
                np.testing.assert_array_equal(answer, correct_answer(a, b))

    def test_hand_calculated_4x4(self):
        ones = np.ones((4, 4), dtype=int)
        _, r = Chip(grid_size=4, bytes_per_tick=16).multiply(ones, ones)
        self.assertEqual(r.calc_ticks, 10)       # 4 + 4 + 4 - 2
        self.assertEqual(r.bytes_loaded, 32)     # two 4x4 inputs, 1 byte each
        self.assertEqual(r.bytes_saved, 64)      # 16 totals, 4 bytes each
        self.assertEqual(r.waiting_ticks, 6)     # 32/16 + 64/16
        self.assertEqual(r.total_ticks, 16)
        self.assertEqual(r.busy_percent, 25)     # 64 of 16 x 16 chances
        self.assertEqual(r.speed_gops(1000), 8)  # 128 operations in 16 ticks

    def test_bytes_for_several_pieces(self):
        # 8x8 on a 4x4 grid: 4 pieces, each loads 32 + 32 and saves 64 bytes.
        ones = np.ones((8, 8), dtype=int)
        _, r = Chip().multiply(ones, ones)
        self.assertEqual((r.bytes_loaded, r.bytes_saved), (256, 256))

    def test_slow_memory_waits_longer_with_same_answer(self):
        rng = np.random.default_rng(2)
        a, b = rng.integers(-128, 128, (2, 9, 9))
        fast, fast_report = Chip(bytes_per_tick=64).multiply(a, b)
        slow, slow_report = Chip(bytes_per_tick=2).multiply(a, b)
        np.testing.assert_array_equal(fast, slow)
        self.assertEqual(fast_report.calc_ticks, slow_report.calc_ticks)
        self.assertGreater(slow_report.waiting_ticks, fast_report.waiting_ticks)

    def test_bad_inputs_are_refused(self):
        good = np.ones((2, 2), dtype=int)
        for bad in (good * 128, good * 0.5, np.ones((3, 2), dtype=int)):
            with self.assertRaises(ValueError):
                Chip().multiply(good, bad)


if __name__ == "__main__":
    unittest.main()
