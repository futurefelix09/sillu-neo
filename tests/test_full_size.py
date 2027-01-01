"""Checks Sillu Neo at its full size, as in FULL (hardware/soc_t2.py)."""
import unittest

import numpy as np

from chip.engine import FastModel
from chip.half import half_size
from chip.ram import Ram
from digits.data import crop, load
from digits.image_model import fold
from games import Bricks, Console, Run
from hardware.soc_t2 import FULL
from hardware.verilog import TOOLS
from run_images import image_program
from tests.test_fast_engine import circuits
from tests.test_images import random_model


LITTLE = {"SEEN_X": 176, "FRONT_X": 8, "SYNC_X": 8, "BACK_X": 16, "SEEN_Y": 128, "FRONT_Y": 1, "SYNC_Y": 2, "BACK_Y": 150}


@unittest.skipUnless(TOOLS.exists(), "needs OSS CAD Suite")
class FullSizeTests(unittest.TestCase):
    def check_game(self, game, keys):
        seen, drawn, _ = game.film(keys)
        python = game.in_python(keys)[0]
        for i, ((depth, colour), ticks, gpu) in enumerate(zip(seen, drawn, python, strict=True)):
            self.assertTrue(np.array_equal(depth, gpu.depth) and np.array_equal(colour, gpu.colour), i)
            if i:                               # before the first one it still wipes its memory
                self.assertLessEqual(abs(ticks - gpu.ticks), 10)

    def test_run_like_python(self):
        self.check_game(Run(**FULL), [0, 16, 32, 0, 0, 1, 0, 4, 0, 2, 0, 0])

    def test_bricks_like_python(self):
        self.check_game(Bricks(**FULL), [0, 1, 16, 0, 2, 2, 0, 1, 1, 0])

    def test_full_screen(self):
        """The monitor shows whole pictures in the right order, while the next one is drawn."""
        game = Run(**FULL)
        self.assertEqual(game.slow, 10)     # 400 MHz, and still 60 pictures a second on the monitor
        result = game.connected([0, 16, 32], 1, 1, screen=True, rest=3 * 1056 * 628 * game.slow)
        order = []
        for dots in result.shown:
            same = [i for i, (_, colour) in enumerate(result.seen) if np.array_equal(dots, colour)]
            self.assertTrue(same or not dots.any())
            order += same[:1]
        self.assertEqual(order, sorted(order))
        self.assertEqual(set(order), {0, 1, 2})

    def test_console_loads_both_games(self):
        console = Console(**FULL)
        for number, keys in ((1, [0, 16, 32, 0]), (2, [0, 16, 1, 2])):
            seen = console.connected(keys, 1, 1, flash=console.flash, choose=[number]).seen
            for (depth, colour), gpu in zip(seen, console.games[number].in_python(keys)[0], strict=True):
                self.assertTrue(np.array_equal(depth, gpu.depth) and np.array_equal(colour, gpu.colour))

    def test_threads_change_nothing(self):
        """The ways to simulate do exactly the same: with and without the C compiler, and with
        three threads that share the work. Every answer, tick, note, picture and dot on the
        screen. Also when a game is loaded from the flash chip."""
        light = dict(size=(160, 120), monitor=LITTLE)
        for chip in (light, dict(FULL, monitor=None, mhz=40)):
            results = []
            for threads, use_c in ((3, False), (1, False), (1, None), (3, None)):
                console = Console(**chip)
                console.threads, console.use_c = threads, use_c
                results.append(console.connected([0, 16, 32, 0, 1, 0], 1, 1, flash=console.flash, choose=[1],
                                                 screen=chip is light, rest=120000))
            one = results[0]
            self.assertEqual(len(one.seen), 6)
            for other in results[1:]:
                self.assertEqual((one.said, one.drawn, one.notes), (other.said, other.drawn, other.notes))
                for (depth, colour), (depth_2, colour_2) in zip(one.seen, other.seen, strict=True):
                    self.assertTrue(np.array_equal(depth, depth_2) and np.array_equal(colour, colour_2))
                if chip is light:
                    self.assertTrue(len(one.shown) and np.array_equal(one.shown, other.shown))

    def compare_ai(self, model, inputs):
        """Returns the ticks with 16 and with 64 multipliers. Both give the right answers."""
        ticks = []
        for together in (4, 16):
            fast = FastModel(model, together)
            fast.machine.write(fast.places[0], inputs)
            data = fast.machine.data.copy()
            report = fast.machine.run(fast.program)
            memory, on_chip, error = circuits(fast.program, data, fast.machine.weights, together=together)[0]
            self.assertFalse(error)
            self.assertTrue(np.array_equal(memory, fast.machine.data))
            self.assertEqual(on_chip, report.total_ticks)
            self.assertTrue(np.array_equal(fast.machine.read(fast.places[-1], (fast.sizes[-1],)), model.scores(inputs[None])[0]))
            ticks.append(on_chip)
        self.assertLessEqual(len(fast.machine.weights), FULL["weight_bytes"])
        self.assertLessEqual(len(fast.machine.data), FULL["memory_bytes"])
        return ticks

    def test_digits_are_read_faster(self):
        model, side, _ = image_program()
        rng = np.random.default_rng(0)
        inputs = (rng.integers(0, 128, model.sizes[0]) * (rng.random(model.sizes[0]) < 0.3)).astype(np.int8)
        slow, fast = self.compare_ai(model, inputs)
        self.assertGreater(slow / fast, 2.5)

    def test_half_size_weights(self):
        """The digit reader with weights of 4 bits: half the memory, and hardly more mistakes."""
        model, side, _ = image_program()
        images, labels = load("t10k")
        inputs = fold(crop(images, side), side)
        small = half_size(model)
        right = [(m.scores(inputs).argmax(axis=1) == labels).mean() for m in (model, small)]
        self.assertGreater(right[1], 0.994)
        self.assertGreater(right[1], right[0] - 0.002)
        self.compare_ai(small, inputs[0])
        for together in (4, 16):
            before, after = (len(FastModel(m, together).machine.weights) for m in (model, small))
            self.assertLess(after, 0.53 * before)

    def test_a_big_model(self):
        """Much too big for the light version: more than 600 KB of weights."""
        model, _, inputs = random_model(5, 32, ((3, 64, 2), (3, 128, 2), (3, 512, 1)), 24)
        weights = sum(w.nbytes for w, _, _ in model.layers)
        self.assertGreater(weights, 600_000)
        slow, fast = self.compare_ai(model, inputs[0])
        self.assertGreater(slow / fast, 3)

    def test_a_bigger_model_fits(self):
        """1.3 million weights do not fit in 1 MB, unless they are small."""
        model, _, inputs = random_model(6, 32, ((3, 64, 2), (3, 256, 2), (3, 512, 1)), 24)
        self.assertGreater(sum(w.size for w, _, _ in model.layers), FULL["weight_bytes"])
        self.compare_ai(half_size(model), inputs[0])

    def test_a_model_from_the_ram(self):
        """3 million weights, also of half the size, do not fit in 1 MB. So they come from the RAM."""
        model, _, inputs = random_model(8, 12, ((3, 128, 1), (3, 512, 1)), 1200)
        model, place = half_size(model), 2046 << 20
        fast = FastModel(model, 16, FULL["weight_bytes"], Ram(FULL["ram_mb"]), place)
        self.assertTrue(fast.in_ram)
        fast.machine.write(fast.places[0], inputs[0])
        data = fast.machine.data.copy()
        memory, ticks, error = circuits(fast.program, data, fast.machine.weights, together=16,
                                        ram=(fast.machine.ram, place, 2 << 20))[0]
        report = fast.machine.run(fast.program)
        self.assertFalse(error)
        self.assertEqual(ticks, report.total_ticks)
        self.assertTrue(np.array_equal(memory, fast.machine.data))
        self.assertTrue(np.array_equal(fast.machine.read(fast.places[-1], (1200,)), model.scores(inputs[:1])[0]))


if __name__ == "__main__":
    unittest.main()
