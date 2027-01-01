"""Checks the four teams of Sillu Neo: together they give the same answers as four separate runs,
and the circuits do what Python says on every tick."""
import unittest
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from chip.engine import Engine, FastModel, assemble
from chip.half import half_size
from chip.ram import Ram
from chip.writer import StoryWriter
from hardware.verilog import TOOLS
from tests.test_fast_engine import CircuitTests, circuits, random_program
from tests.test_images import random_model
from tests.test_writer import writer

SIZE, WEIGHTS, PLACE = 2048, 32768, 3 << 20        # bytes of each team; where its weights are in the RAM


def random_flow(rng):
    """Smart fetching of any shape, then a FETCH and a LOOK."""
    words, blocks = int(rng.integers(1, 9)), int(rng.integers(1, 3))
    size, half = int(rng.choice([1, 4])), rng.random() < 0.4
    answers = 1024 if size == 4 else 512
    return [f"SHIFT {rng.integers(4, 14)}", "SET r2, 0", "TABLE r2", f"SET r0, {PLACE // 128}", "SET r1, 0",
            f"SET r3, {answers}", f"FLOW {size}, {4 * words}, {64 * blocks}{', half' * half}", "SHIFT 9", "SET r7, 0",
            "FETCH 8", "SET r2, 0", "SET r3, 256", "LOOK 1, 16, 32", "STOP"]


def example(rng, kind):
    """A program, what is in the memories of 4 teams, and a RAM."""
    zeros = rng.random((4, SIZE)) < rng.choice([0.2, 0.7, 0.95], (4, 1))
    data = np.where(zeros, 0, rng.integers(0, 256, (4, SIZE))).astype(np.uint8)
    weights = rng.integers(0, 256, (4, WEIGHTS), dtype=np.uint8)
    ram = Ram(8, int(rng.choice([40, 200, 500])))
    ram.write(PLACE, rng.integers(0, 256, 1 << 14, dtype=np.uint8))
    if kind == "look":
        weights[0].view("<i4")[:] = np.where(rng.random(WEIGHTS // 4) < 0.5, weights[0].view("<i4") >> 12, weights[0].view("<i4"))
        return random_program(rng, SIZE, WEIGHTS, 16), data, weights, ram
    return assemble("\n".join(random_flow(rng)), 16), data, weights, ram


class TeamTests(unittest.TestCase):
    def test_like_four_separate_runs(self):
        rng = np.random.default_rng(1)
        for number in range(24):
            program, data, weights, ram = example(rng, ("look", "flow")[number % 2])
            working = 1 + number // 2 % 4
            together = Engine(SIZE, weights.reshape(-1).copy(), 16, ram, 4)
            together.data[:] = data.reshape(-1)
            together.working = working
            report = together.run(program)
            ticks = []
            for t in range(4):
                alone = Engine(SIZE, weights[0].copy(), 16, ram)
                alone.data[:] = data[t]
                if t < working:
                    ticks.append(alone.run(program).total_ticks)
                np.testing.assert_array_equal(together.data.reshape(4, -1)[t], alone.data)
            self.assertGreaterEqual(report.total_ticks, max(ticks))
            if working == 1:
                self.assertEqual(report.total_ticks, ticks[0])

    def test_four_stories(self):
        """Each team remembers its own story."""
        model, stories = writer(5, vocab=200)
        four, one = StoryWriter(model, stories), StoryWriter(model, stories)
        four.load(Ram(4), 0, 1 << 17, 32768, teams=4)
        alone = []
        for story in stories:
            one.load(Ram(4), 0, 1 << 17, 32768)
            alone.append([one.step(word, position) for position, word in enumerate(story[:20])])
        for position in range(20):
            names, scores, report = four.step(stories[:, position], position)
            separate = [a[position] for a in alone]
            np.testing.assert_array_equal(names, [s[0] for s in separate])
            np.testing.assert_array_equal(scores, [s[1] for s in separate])
            self.assertLess(report.total_ticks, 1.5 * max(s[2].total_ticks for s in separate))
            self.assertEqual(report.outside_bytes < 2 * separate[0][2].outside_bytes, True)

    def test_four_pictures(self):
        """Models of all kinds: from the chip's own memory and from the RAM, with image layers."""
        plain = random_model(5)[0]
        half = half_size(random_model(6, 14, ((3, 20, 1), (3, 12, 2)), 5)[0])
        for model, more in ((plain, {}), (half, {}), (plain, dict(weight_bytes=1 << 15, ram=Ram(4)))):
            inputs = random_model(7)[2][:6]
            one, four = (FastModel(model, 16, teams=teams, **more) for teams in (1, 4))
            (scores, reports), (scores_4, reports_4) = one.run(inputs), four.run(inputs)
            np.testing.assert_array_equal(scores, scores_4)
            self.assertEqual(len(reports_4), 2)                     # four and two at the same time
            self.assertLess(sum(r.total_ticks for r in reports_4), sum(r.total_ticks for r in reports))

    def test_impossible(self):
        for settings in (dict(teams=2), dict(teams=4, together=4)):
            with self.assertRaises(ValueError):
                Engine(1024, np.zeros(1 << 14, np.uint8), **{"together": 16, **settings})
        engine = Engine(1024, np.zeros(1 << 14, np.uint8), 16, None, 4)
        with self.assertRaises(ValueError):         # not into the memory of the next team
            engine.run(assemble("SET r1, 1008\nLOOK 1, 32, 16\nSTOP", 16))


@unittest.skipUnless(TOOLS.exists(), "needs OSS CAD Suite")
class TeamCircuitTests(unittest.TestCase):
    compare = CircuitTests.compare

    def test_random_programs(self):
        rng = np.random.default_rng(2)
        jobs = []
        for number in range(12):
            program, data, weights, ram = example(rng, ("look", "flow")[number % 2])
            jobs.append((program, data.reshape(-1), weights.reshape(-1), 1, number < 2, 16, (ram, PLACE, 1 << 14), 4, 4 - number // 2 % 4))
        with ThreadPoolExecutor(3) as pool:
            work = list(pool.map(lambda job: self.compare(*job), jobs))
        self.assertGreater(min(work), 0)    # a program that does nothing would test nothing

    def test_stories(self):
        model, stories = writer(7, vocab=100, layers=1)
        whole = StoryWriter(model, stories)
        whole.load(Ram(4), 0, 1 << 16, 16384, teams=4)
        jobs, engine = [], whole.machine
        for position in range(18):
            working = 3 if position == 17 else 4
            before = engine.data.copy(), engine.weights.copy()
            _, _, report = whole.step(stories[:working, position], position)
            if position in (0, 16, 17):
                # The words were written before the start. Everything else is as it was.
                data = before[0].reshape(4, -1)
                for t in range(working):
                    data[t, whole.places["X"]:][:4 * whole.dim] = whole.numbers[stories[t, position]].astype("<i4").view(np.uint8)
                    data[t, whole.places["ANGLES"]:][:2 * whole.head] = whole.angles[position].astype("<i2").reshape(-1).view(np.uint8)
                jobs.append((list(whole.program), data.reshape(-1), before[1], working, engine.data.copy(), report.total_ticks))

        def check(job):
            program, data, weights, working, after, ticks = job
            (memory, circuit_ticks, error), = circuits(program, data, weights, 1, False, 16,
                                                       (whole.ram, 0, -(-whole.ram_end // 4) * 4), 4, working)
            self.assertFalse(error)
            np.testing.assert_array_equal(memory, after)
            self.assertEqual(circuit_ticks, ticks)
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(check, jobs))


if __name__ == "__main__":
    unittest.main()
