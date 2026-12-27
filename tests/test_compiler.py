import unittest

import numpy as np

from chip import Machine, assemble, compile_model


def random_model(rng, sizes, use_bias=True):
    return [(rng.standard_normal((a, b)) / a**0.5,
             rng.standard_normal(b) * 0.3 if use_bias else None)
            for a, b in zip(sizes, sizes[1:])]


def decimal_answer(layers, inputs):
    x = inputs / 127
    for i, (w, b) in enumerate(layers):
        x = x @ w + (0 if b is None else b)
        if i < len(layers) - 1:
            x = np.maximum(x, 0)
    return x


def whole_number_answer(model, inputs):
    """What the chip should give, worked out by NumPy alone."""
    x = inputs.astype(np.int64)
    for i, (w, b, shift) in enumerate(model.layers):
        x = x @ w.astype(np.int64) + b
        if i < len(model.layers) - 1:
            x = np.clip(np.floor(x / 2**shift + (0.5 if shift else 0)), 0, 127).astype(np.int64)
    return x


class CompilerTests(unittest.TestCase):
    def test_many_model_shapes_match_numpy(self):
        rng = np.random.default_rng(6)
        for case in range(60):
            sizes = rng.integers(1, 40, rng.integers(2, 6)).tolist()
            layers = random_model(rng, sizes, use_bias=case % 2 == 0)
            inputs = rng.integers(-128, 128, (rng.integers(1, 20), sizes[0]), dtype=np.int8)
            model = compile_model(layers, inputs, grid_size=int(rng.choice([1, 3, 4, 16])))
            correct = whole_number_answer(model, inputs)
            for _ in range(2):  # twice, to show a run does not damage the weights
                scores, _ = model.run(inputs)
                np.testing.assert_array_equal(scores, correct, err_msg=str(sizes))

    def test_tick_by_tick_gives_same_result(self):
        rng = np.random.default_rng(7)
        layers = random_model(rng, [21, 18, 9, 5])
        inputs = rng.integers(0, 128, (6, 21), dtype=np.int8)
        fast, fast_report = compile_model(layers, inputs, grid_size=4).run(inputs)
        slow, slow_report = compile_model(layers, inputs, grid_size=4, fast=False).run(inputs)
        np.testing.assert_array_equal(fast, slow)
        self.assertEqual(fast_report, slow_report)

    def test_close_to_the_original_decimals(self):
        rng = np.random.default_rng(8)
        layers = random_model(rng, [200, 100, 50, 10])
        inputs = rng.integers(0, 128, (200, 200), dtype=np.int8)
        model = compile_model(layers, inputs)
        scores, _ = model.run(inputs)
        correct = decimal_answer(layers, inputs)
        error = np.sqrt(((scores * model.output_scale - correct) ** 2).mean())
        self.assertLess(error, 0.05 * np.sqrt((correct**2).mean()))

    def test_bias_command(self):
        machine = Machine(grid_size=2)
        machine.write(0, np.array([1, 0, 0, 1], dtype=np.int8))
        machine.write(4, np.array([1000, -7], dtype=np.int32))
        machine.run(assemble("SET r1, 0\nSET r2, 4\nSET r3, 12\nBIAS r2\n"
                             "LOADA r1, 2\nLOADB r1, 2\nMUL\nSAVE r3, 8\nSTOP"))
        np.testing.assert_array_equal(machine.read(12, (2, 2)), [[1001, -7], [1000, -6]])

    def test_bad_models_are_refused(self):
        x = np.zeros((2, 4), dtype=np.int8)
        good = np.ones((4, 3))
        for layers in ([], [(good, np.ones(2))], [(good, None), (good, None)],
                       [(good * np.nan, None)], [(np.ones(4), None)]):
            with self.assertRaises(ValueError):
                compile_model(layers, x)
        model = compile_model([(good, None)], x)
        for bad in (x.astype(float), x[:, :3]):
            with self.assertRaises(ValueError):
                model.run(bad)


class OneAtATimeTests(unittest.TestCase):
    def test_same_scores_with_less_work(self):
        rng = np.random.default_rng(12)
        for bias in (True, False):
            layers = [(rng.standard_normal((a, b)), rng.standard_normal(b) if bias else None)
                      for a, b in ((30, 13), (13, 9), (9, 6))]
            inputs = rng.integers(0, 128, (20, 30), dtype=np.int8)
            inputs[inputs < 60] = 0
            normal = compile_model(layers, inputs, grid_size=4)
            one = compile_model(layers, inputs, grid_size=4, one_at_a_time=True)
            np.testing.assert_array_equal(normal.run(inputs)[0], one.run(inputs)[0])
            alone, report = normal.run(inputs[:1])[1], one.run(inputs[:1])[1]
            self.assertLess(report.total_ticks, alone.total_ticks / 2)
            self.assertLess(report.bytes_loaded, alone.bytes_loaded / 2)


if __name__ == "__main__":
    unittest.main()
