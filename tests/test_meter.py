import unittest

import numpy as np
from PIL import Image

from digits.model import train
from meter.damage import TESTS, damage_batch, spoil
from meter.find import cut_meter, find_wheels
from meter.number import LAST_WHEEL_LIMITS, best_digit, build_numbers, check_numbers, read_numbers
from meter.data import ANSWERS, FILE, FULL, PIXELS, TEST_FROM, balanced_pick, load, load_full, load_white, score, shares, to_pixels


def drawn_meter(wheels=8, white=0, hide=()):
    """A simple drawing of a meter. Every wheel shows a bar, further down each time."""
    grey = np.full((400, 900), 40, np.uint8)
    grey[60:340, 60:840] = 220  # the plate
    boxes = []
    for i in range(wheels):
        left, top = 110 + 85 * i, 150 + 3 * i
        boxes.append((left, top, left + 40, top + 80))
        if i in hide:
            continue
        grey[top:top + 80, left:left + 40] = 30
        ink = 230
        if i < white:
            grey[top + 7:top + 73, left + 7:left + 33] = 230  # about half stays dark, as in photos
            ink = 30
        grey[top + 15 + 5 * i:top + 25 + 5 * i, left + 10:left + 30] = ink
    return grey, np.array(boxes)


class FindTests(unittest.TestCase):
    def test_finds_all_wheels_in_order(self):
        grey, boxes = drawn_meter()
        found, seen = find_wheels(grey)
        self.assertEqual(seen, 8)
        self.assertLess(abs(found - boxes).max(), 4)

    def test_fills_in_hidden_wheels(self):
        grey, boxes = drawn_meter(hide=(3, 5))
        found, seen = find_wheels(grey)
        self.assertEqual(seen, 6)
        self.assertLess(abs(found - boxes).max(), 6)

    def test_gives_up_instead_of_guessing(self):
        self.assertEqual(find_wheels(drawn_meter(hide=(0, 3, 5))[0]), (None, 0))
        self.assertEqual(find_wheels(np.full((400, 900), 100, np.uint8)), (None, 0))
        self.assertEqual(cut_meter(Image.fromarray(np.zeros((400, 900), np.uint8))), (None, 0))

    def test_white_wheels_look_like_black_ones(self):
        windows, _ = cut_meter(Image.fromarray(drawn_meter(white=4)[0]), white=4)
        self.assertEqual(windows.shape, (8, 44, 28))
        for i, window in enumerate(windows):  # a bright bar on a dark wheel, further down each time
            self.assertLess(np.median(window[6:38, 6:22]), 60)
            bar = np.flatnonzero(window[4:40, 14] > 150)
            # White wheels are cut at the paper: 66 of the 80 pixels, starting 7 lower.
            middle = (13 + 5 * i) * 40 / 66 if i < 4 else (20 + 5 * i) / 2
            self.assertLess(abs(bar.mean() + 2 - middle), 2)


class MeterTests(unittest.TestCase):
    def test_shares(self):
        result = shares(np.array([3.25, 9.75, 4.0]))
        self.assertAlmostEqual(result[0, 3], 0.75)
        self.assertAlmostEqual(result[0, 4], 0.25)
        self.assertAlmostEqual(result[1, 9], 0.25)
        self.assertAlmostEqual(result[1, 0], 0.75)  # after 9 comes 0
        self.assertAlmostEqual(result[2, 4], 1.0)
        np.testing.assert_allclose(result.sum(axis=1), 1)

    def test_score_by_hand(self):
        # Clear: 9.95 is a 0, and 3.1 is a 3 and not a 4.
        # Half-turned: 3.5 may be 3 or 4, 9.5 may be 9 or 0.
        positions = np.array([9.95, 3.1, 3.1, 3.5, 3.5, 9.5, 9.5])
        guesses = np.array([0, 3, 4, 4, 5, 0, 8])
        sure = np.array([True, True, False, True, True, True, False])
        r = score(guesses, positions, sure)
        self.assertEqual((r["clear"]["photos"], r["clear"]["wrong"]), (3, 1))
        self.assertEqual((r["turned"]["photos"], r["turned"]["wrong"]), (4, 2))
        self.assertEqual(r["clear"]["wrong_when_sure"], 0)
        self.assertEqual(r["turned"]["wrong_when_sure"], 1)

    def test_pixels_fit_the_chip(self):
        pixels = to_pixels(np.random.default_rng(0).integers(0, 256, (5, 44, 28)), 2, -2)
        self.assertEqual((pixels.shape, pixels.dtype), ((5, PIXELS), np.int8))
        self.assertEqual((pixels.min(), pixels.max()), (0, 127))
        self.assertEqual(to_pixels(np.full((1, 44, 28), 80)).max(), 0)  # nothing to see

    def test_training_with_shares_matches_training_with_digits(self):
        rng = np.random.default_rng(1)
        x, digits = rng.integers(0, 128, (32, 8)), rng.integers(0, 10, 32)
        a, b = (train([8, 6, 10], [(x, answers)] * 5, 5, np.random.default_rng(2))
                for answers in (digits, np.eye(10, dtype=np.float32)[digits]))
        for (w1, b1), (w2, b2) in zip(a, b):
            np.testing.assert_allclose(w1, w2, rtol=1e-4, atol=1e-6)
            np.testing.assert_allclose(b1, b2, rtol=1e-4, atol=1e-6)

    def test_damage_keeps_pictures_usable(self):
        windows = np.random.default_rng(3).integers(0, 256, (6, 44, 28)).astype(np.float32)
        before = windows.copy()
        spoiled = damage_batch(windows, np.random.default_rng(4))
        self.assertEqual(spoiled.shape, windows.shape)
        self.assertTrue(0 <= spoiled.min() and spoiled.max() <= 255)
        self.assertFalse(np.array_equal(spoiled, windows))
        for name in TESTS:
            result = spoil(windows, name)
            self.assertEqual(result.shape, windows.shape)
            np.testing.assert_array_equal(result, spoil(windows, name))  # always the same
            self.assertEqual(np.array_equal(result, windows), name == "As they are")
        np.testing.assert_array_equal(windows, before)  # the originals are not changed

    def test_best_digit_by_hand(self):
        scores = np.array([[0, 0, 80, 100, 0, 0, 0, 0, 0, 0], [90, 0, 0, 0, 0, 0, 0, 0, 0, 100]])
        # 3 has the best score. But if the wheel is 3 quarters past its digit, it is a 2.
        self.assertEqual(best_digit(scores, np.array([0, 0]))[0].tolist(), [3, 9])
        digits, lead = best_digit(scores, np.array([3, 3]))
        self.assertEqual(digits.tolist(), [2, 9])  # after 9 comes 0
        self.assertEqual(lead.tolist(), [(80 + 300) - 3 * 80, (100 + 270) - 3 * 100])

    def test_whole_numbers_with_a_perfect_reader(self):
        limits = [1000 * np.log((1 - p) / p) for p in LAST_WHEEL_LIMITS]
        rng = np.random.default_rng(6)
        values = np.concatenate([[9998.5, 99999.5, 0.5, 9999.02, 19989.3, 4827.4],
                                 rng.uniform(0, 1e5, 3000), rng.integers(0, 1e4, 3000) * 10 + rng.uniform(9, 10, 3000)])
        positions, turned = np.zeros((len(values), 5)), values % 10 - 9
        positions[:, 4] = values % 10
        for wheel in (3, 2, 1, 0):
            digit = values.astype(int) // 10 ** (4 - wheel) % 10
            positions[:, wheel] = digit + np.maximum(turned, 0)
            turned = np.where(digit == 9, turned, -1)
        scores = np.log(np.maximum(shares(positions.reshape(-1)), 1e-5)).reshape(-1, 5, 10) * 1000
        digits, sure = read_numbers(scores, limits, 100)
        right, answered = check_numbers(digits, sure, values)
        self.assertTrue(right.all())
        self.assertGreater(answered.mean(), 0.95)
        self.assertEqual(digits[:3].tolist(), [[0, 9, 9, 9, 8], [9, 9, 9, 9, 9], [0, 0, 0, 0, 0]])

    def test_check_numbers_by_hand(self):
        digits = np.array([[1, 2], [1, 3], [1, 2], [2, 2], [0, 0]])
        sure = np.array([[1, 1], [1, 1], [1, 0], [1, 1], [1, 1]], bool)
        values = np.array([12.5, 12.9, 12.5, 12.5, 99.95])
        right, answered = check_numbers(digits, sure, values)
        self.assertEqual(right.tolist(), [True, True, True, False, True])
        self.assertEqual(answered.tolist(), [True, True, False, True, True])

    @unittest.skipUnless(FILE.exists(), "needs the meter photos")
    def test_built_numbers_use_fitting_photos(self):
        rows, values = build_numbers("practice", 200, np.random.default_rng(7), 0.5)
        positions = load("practice")[1][rows]
        self.assertEqual(rows.shape, (200, 5))
        self.assertLess(abs((positions[:, 4] - values % 10 + 5) % 10 - 5).max(), 0.051)
        parked = values % 10 < 9
        upper = (positions[parked, 3] - values[parked].astype(int) // 10 % 10 + 5) % 10 - 5
        self.assertTrue((upper > -0.11).all() and (upper < 0.21).all())

    def test_balanced_pick(self):
        positions = np.array([1.0] * 990 + [2.5] * 10)
        pick = balanced_pick(positions, np.random.default_rng(5), 1000)
        self.assertTrue(400 < (positions[pick] == 2.5).sum() < 600)

    @unittest.skipUnless(FILE.exists(), "needs the meter photos")
    def test_no_day_is_used_twice(self):
        sizes = [len(load(kind)[1]) for kind in ("train", "practice", "test")]
        self.assertEqual(sum(sizes), len(np.load(FILE)["day"]))
        saved = np.load(FILE)
        self.assertEqual(sizes[2], (saved["day"] >= "2026-05-15").sum())

    @unittest.skipUnless(ANSWERS.exists(), "needs the photos of the whole meter")
    def test_final_test_photos_are_never_used_for_training(self):
        number, day = np.load(ANSWERS)["number"], np.array([t[:10] for t in np.load(FULL)["time"]])
        self.assertTrue((number[day >= TEST_FROM] == -1).all())
        self.assertEqual(len(load_white("test")[1]), 0)
        sizes = [len(load_full(kind)["time"]) for kind in ("train", "practice", "test")]
        self.assertEqual(sum(sizes), len(day))
        self.assertEqual(len(load_white("train")[1]) + len(load_white("practice")[1]),
                         4 * (number >= 0).sum())


if __name__ == "__main__":
    unittest.main()
