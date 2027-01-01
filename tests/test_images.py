"""Checks AI models with image layers: the trainer, the translator and the real circuits."""
import unittest

import numpy as np

from chip.images import ImageModel
from digits.image_model import fold, forward, start, train
from hardware.verilog import TOOLS, VerilogChip

DESIGN = ((3, 8, 1), (3, 12, 2))


def random_model(seed, side=14, design=DESIGN, answers=10):
    rng = np.random.default_rng(seed)
    layers = [(w, rng.standard_normal(b.shape) * 0.1, s) for w, b, s in start(side, design, answers, rng)]
    pixels = rng.integers(0, 128, (20, side * side), dtype=np.int8) * (rng.random((20, side * side)) < 0.6)
    return ImageModel(layers, side // 2, 4, fold(pixels, side)), layers, fold(pixels, side)


class ImageTests(unittest.TestCase):
    def test_fold_puts_each_square_together(self):
        self.assertEqual(fold(np.arange(16)[None], 4)[0].tolist(),
                         [0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15])

    def test_chip_commands_give_the_quick_scores(self):
        for seed, side, design, answers in ((0, 14, DESIGN, 10), (1, 18, ((3, 4, 1), (3, 8, 1), (3, 16, 2)), 4),
                                            (2, 16, ((5, 8, 1),), 3), (3, 14, ((2, 8, 2), (2, 4, 1)), 9)):
            model, _, inputs = random_model(seed, side, design, answers)
            self.assertTrue(np.array_equal(model.run(inputs)[0], model.scores(inputs)), seed)

    def test_whole_numbers_stay_close_to_the_decimals(self):
        model, layers, inputs = random_model(4)
        exact = forward(layers, inputs)
        error = model.scores(inputs) * model.output_scale - exact
        self.assertLess(np.abs(error).max(), 0.1 * np.abs(exact).max())

    @unittest.skipUnless(TOOLS.exists(), "needs OSS CAD Suite")
    def test_circuits_give_the_same_bytes_and_ticks(self):
        model, _, inputs = random_model(5)
        chip = VerilogChip(4, model.memory_bytes + -model.memory_bytes % 4, 128)
        for one in inputs[:3]:
            data = np.zeros(chip.memory_bytes, dtype=np.uint8)
            data[:model.memory_bytes] = model.machine.data
            data[:one.size] = one.view(np.uint8)
            after, ticks, error = chip.run(model.program, data)
            scores, reports = model.run(one[None])
            self.assertFalse(error)
            self.assertEqual(ticks, reports[0].total_ticks)
            self.assertTrue(np.array_equal(after[:model.memory_bytes], model.machine.data.view(np.uint8)))
            place = model.places[-1]
            self.assertEqual(after[place:place + 40].copy().view("<i4").tolist(), scores[0].tolist())

    def test_trainer_learns_a_shape_wherever_it_is(self):
        """A cross or a square, at a random place."""
        rng = np.random.default_rng(0)
        cross = np.array([[1, 0, 1], [0, 1, 0], [1, 0, 1]])
        square = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]])

        def batch(count):
            pixels, answers = np.zeros((count, 14, 14), dtype=np.int8), rng.integers(0, 2, count)
            for p, a in zip(pixels, answers):
                y, x = rng.integers(0, 12, 2)
                p[y:y + 3, x:x + 3] = (square if a else cross) * 120
            return pixels.reshape(count, -1), answers
        layers = train(14, DESIGN, (batch(64) for _ in range(1500)), 1500, rng, drop=0.1)
        pixels, answers = batch(500)
        self.assertGreater((forward(layers, fold(pixels, 14)).argmax(axis=1) == answers).mean(), 0.97)

    def test_first_step_goes_downhill_for_every_kind_of_weight(self):
        """The first step moves each number against its slope. Measure the slope by hand."""
        design = ((3, 4, 1), (3, 8, 2))
        rng = np.random.default_rng(3)
        pixels = rng.integers(0, 128, (8, 196), dtype=np.int8)
        answers = rng.integers(0, 10, 8)
        before = start(14, design, 10, np.random.default_rng(7))
        after = train(14, design, [(pixels, answers)], 2, np.random.default_rng(7), smooth=0, drop=0)

        def loss(model):
            scores = forward(model, fold(pixels, 14)).astype(np.float64)
            scores -= scores.max(axis=1, keepdims=True)
            return -(scores[np.arange(8), answers] - np.log(np.exp(scores).sum(axis=1))).mean()
        checked = 0
        for layer in range(3):
            for kind in (0, 1):
                moved = after[layer][kind] - before[layer][kind]
                numbers = before[layer][kind].reshape(-1)
                for i in rng.choice(numbers.size, min(12, numbers.size), replace=False):
                    value = numbers[i]
                    numbers[i] = value + 0.003
                    up = loss(before)
                    numbers[i] = value - 0.003
                    slope = (up - loss(before)) / 0.006
                    numbers[i] = value
                    if abs(slope) > 0.003:
                        checked += 1
                        self.assertEqual(np.sign(moved.reshape(-1)[i]), -np.sign(slope), (layer, kind, i, slope))
        self.assertGreater(checked, 30)

    def test_mistakes_are_explained(self):
        rng = np.random.default_rng(0)
        with self.assertRaisesRegex(ValueError, "layer 1"):
            ImageModel(start(14, DESIGN, 10, rng), 9, 8, np.zeros((1, 648), np.int8))
        model, *_ = random_model(0)
        with self.assertRaisesRegex(ValueError, "196"):
            model.run(np.zeros((1, 100), np.int8))


if __name__ == "__main__":
    unittest.main()
