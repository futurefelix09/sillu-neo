import unittest

import numpy as np

from chip import Machine, Report, assemble, energy_nj
from chip.small import GROUP, pack, packed_size, unpack
from chip.vector import BEST_COUNT
from chip.language import LanguageModel, StoryChip, normal_scores


def tiny_model(seed=0, dim=32, hidden=48, vocab=64, layers=2, heads=2, max_words=12):
    rng = np.random.default_rng(seed)

    def weights(rows, cols):
        return (rng.standard_normal((rows, cols)) / cols**0.5).astype(np.float32)

    def gains():
        return rng.uniform(0.5, 1.5, dim).astype(np.float32)

    return LanguageModel(
        words=rng.standard_normal((vocab, dim)).astype(np.float32),
        layers=[dict(wq=weights(dim, dim), wk=weights(dim, dim), wv=weights(dim, dim),
                     wo=weights(dim, dim), w1=weights(hidden, dim),
                     w2=weights(dim, hidden), w3=weights(hidden, dim),
                     norm1=gains(), norm2=gains()) for _ in range(layers)],
        norm=gains(), heads=heads, max_words=max_words)


EVERY = dict(small_words=False, best_only=False)


def read_all(chip, tokens):
    results = [chip.step(tokens[:, p], p) for p in range(tokens.shape[1])]
    return np.stack([s for s, _ in results], axis=1), [r for _, r in results]


class LanguageTests(unittest.TestCase):
    def test_chip_is_close_to_a_normal_computer(self):
        for seed, n in ((0, 16), (1, 4)):
            model = tiny_model(seed)
            tokens = np.random.default_rng(seed).integers(0, 64, (n, 12))
            scores, _ = read_all(StoryChip(model, grid_size=n, **EVERY), tokens)
            correct = normal_scores(model, tokens)
            error = np.sqrt(((scores - correct) ** 2).mean() / (correct**2).mean())
            self.assertLess(error, 0.03)

    def test_a_new_story_forgets_the_old_one(self):
        model = tiny_model()
        rng = np.random.default_rng(2)
        first, second = rng.integers(0, 64, (2, 4, 8))
        used = StoryChip(model, grid_size=4, **EVERY)
        read_all(used, first)
        fresh = StoryChip(model, grid_size=4, **EVERY)
        np.testing.assert_array_equal(read_all(used, second)[0], read_all(fresh, second)[0])

    def test_tick_by_tick_gives_same_result(self):
        model = tiny_model(layers=1)
        tokens = np.random.default_rng(3).integers(0, 64, (4, 3))
        fast, fast_reports = read_all(StoryChip(model, 4, best_only=False), tokens)
        slow, slow_reports = read_all(StoryChip(model, 4, best_only=False, fast=False), tokens)
        np.testing.assert_array_equal(fast, slow)
        self.assertEqual(fast_reports, slow_reports)

    def test_big_addresses(self):
        chip = StoryChip(tiny_model(), 4)
        for value in (0, 5, 2**23 - 1, 2**23, 30_000_000):
            chip.text = []
            chip._set(r1=value)
            total = sum(int(line.split(",")[1]) for line in chip.text)
            self.assertEqual(total, value)
            assemble("\n".join(chip.text))

    def test_stream_by_hand(self):
        # 4x4 grid, 8 deep. A (32 bytes) is on the chip and B (32 bytes) outside.
        machine = Machine(4, bytes_per_tick=16, memory_bytes=128, on_chip_bytes=96,
                          outside_bytes_per_tick=2)
        machine.write(0, np.ones((4, 8), dtype=np.int8))
        machine.write(96, np.full((8, 4), 2, dtype=np.int8))
        r = machine.run(assemble("SET r2, 96\nSET r3, 32\nSTREAM 8\nSAVE r3, 16\nSTOP"))
        np.testing.assert_array_equal(machine.read(32, (4, 4)), np.full((4, 4), 16))
        self.assertEqual(r.calc_ticks, 14)      # 8 + 4 + 4 - 2
        # Moving takes 2 + 16 ticks, 14 of them while calculating. Saving: 4.
        self.assertEqual(r.waiting_ticks, 4 + 4)
        self.assertEqual(r.outside_bytes, 32)
        self.assertEqual(r.bytes_loaded, 64)

    def test_vector_job_by_hand(self):
        machine = Machine(1, memory_bytes=64)
        machine.write(0, np.array([1, 2, 3, 4], dtype=np.float32))
        machine.write(16, np.array([10, 20, 30, 40], dtype=np.float32))
        r = machine.run(assemble("SET r3, 16\nVEC PLUS, 4\nSTOP"))
        self.assertEqual(machine.read(16, (4,), np.float32).tolist(), [11, 22, 33, 44])
        self.assertEqual(r.vector_ops, 4)
        with self.assertRaisesRegex(ValueError, "no job"):
            assemble("VEC DANCE, 4")

    def test_energy_with_outside_memory(self):
        r = Report(4, 1, 1, 0, bytes_loaded=900, bytes_saved=100, outside_bytes=200,
                   vector_ops=1000)
        e = energy_nj(r, memory_bytes=8192, input_bytes=0)
        self.assertAlmostEqual(e["moving data"], 1.0)      # 800 x 1.25 pJ
        self.assertAlmostEqual(e["outside memory"], 32.5)  # 200 x 162.5 pJ
        self.assertAlmostEqual(e["vector unit"], 4.6)

    def test_small_weights_by_hand(self):
        # Two outputs, 16 inputs. Each group is a small number times a multiplier.
        exact = np.array([[127, -128 + 1] * 8, [7, -8] * 7 + [70, 127]], dtype=np.float32)
        raw, scale = pack(exact, 2)
        self.assertEqual(raw.size, packed_size(16, 2))
        self.assertEqual(raw.size, 2 + 16)  # 2 multipliers, 32 half bytes
        self.assertEqual(scale.tolist(), [1, 1])
        # Multiplier 3, then the pairs (1, -2) and (0, 7) in every other row.
        block = np.array([3, 0x100 - 2] + [0xE1, 0x70] * 8, dtype=np.uint8)
        self.assertEqual(unpack(block, 16, 2)[:2].tolist(), [[3, 4], [0, -14]])

    def test_small_weights_are_close(self):
        weights = np.random.default_rng(4).standard_normal((64, 96)).astype(np.float32)
        for n in (4, 16, 32):
            raw, scale = pack(weights, n)
            size = packed_size(96, n)
            self.assertEqual(raw.size, 64 // n * size)
            back = np.hstack([unpack(raw[i:i + size], 96, n)
                              for i in range(0, raw.size, size)]).T * scale[:, None]
            error = np.sqrt(((back - weights) ** 2).mean() / (weights**2).mean())
            self.assertLess(error, 0.09)
        with self.assertRaises(ValueError):
            pack(weights[:, :GROUP + 1], 4)

    def test_best_words_match_the_full_scores(self):
        model = tiny_model(vocab=256)
        tokens = np.random.default_rng(5).integers(0, 256, (4, 6))
        every, best = StoryChip(model, 4, best_only=False), StoryChip(model, 4)
        for p in range(6):
            scores, _ = every.step(tokens[:, p], p)
            (words, kept), report = best.step(tokens[:, p], p)
            order = np.argsort(-scores, axis=1, kind="stable")[:, :BEST_COUNT]
            np.testing.assert_array_equal(words, order)
            np.testing.assert_array_equal(kept, np.take_along_axis(scores, order, 1))
        self.assertEqual(report.decoded_weights, 256 * 32)

    def test_bigger_grid_gives_same_words(self):
        model = tiny_model(hidden=64)
        tokens = np.random.default_rng(6).integers(0, 64, (32, 5))
        big, small = StoryChip(model, 32), StoryChip(model, 16)
        for p in range(5):
            wide, _ = big.step(tokens[:, p], p)
            narrow, _ = small.step(tokens[:16, p], p)
            np.testing.assert_array_equal(wide[0][:16], narrow[0])


if __name__ == "__main__":
    unittest.main()
