"""Checks that Sillu Neo writes stories: its whole-number model is close to a normal computer, and the
program, the circuits and the whole chip do exactly what the arithmetic says."""
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

import numpy as np

from chip.engine import assemble
from chip.groups import GROUP, make_groups, promising
from chip.helper import KEPT
from chip.language import normal_scores
from chip.ram import Ram
from chip.writer import StoryWriter
from hardware.story_t2 import StoryT2
from hardware.verilog import TOOLS
from tests.test_fast_engine import circuits
from tests.test_language import tiny_model

SMALL = dict(size=(160, 120), painters=8, kept=1, weight_bytes=1 << 17, memory_bytes=32768, ram_mb=4)


def writer(seed=0, strangers=0, **sizes):
    """A tiny model, and stories for it. strangers: so many of its words were never trained."""
    rng = np.random.default_rng(seed)
    model = tiny_model(seed, max_words=256, **sizes)
    if strangers:
        chosen = rng.choice(len(model.words), strangers, replace=False)
        model.words[chosen] = model.words[chosen[0]]
    return model, rng.integers(0, len(model.words), (4, 40))


def in_groups(model, stories, always=1):
    """Groups for the words of this model, trained with these stories."""
    plain, seen = StoryWriter(model, stories), []
    arrow = plain._arrow

    def watch(x):
        seen.append(arrow(x))
        return seen[-1]
    plain._arrow = watch
    plain.scores(stories)
    return make_groups(plain.words, seen[-1].reshape(-1, plain.dim), plain.word_step, always)


class WriterTests(unittest.TestCase):
    def test_close_to_a_normal_computer(self):
        for seed, sizes in ((0, {}), (1, dict(dim=64, heads=4, hidden=80)), (2, dict(dim=48, heads=1, layers=1))):
            model, stories = writer(seed, **sizes)
            whole = StoryWriter(model, stories[2:])
            normal = normal_scores(model, stories[:2])
            error = whole.scores(stories[:2]) * whole.word_step - normal
            self.assertLess(np.sqrt((error**2).mean() / (normal**2).mean()), 0.09)

    def test_one_word_at_a_time(self):
        model, stories = writer(3)
        whole = StoryWriter(model, stories)
        read, wanted = whole.story(), whole.scores(stories[:1])[0]
        for word, scores in zip(stories[0], wanted):
            np.testing.assert_array_equal(read(word), scores)

    def test_words_that_nobody_trained(self):
        """They get no scores, but they can still be read."""
        model, stories = writer(4, strangers=130, vocab=200)
        whole = StoryWriter(model, stories)
        self.assertEqual(len(whole.known), 70)
        both = StoryWriter(model, stories, all_words=True)
        self.assertEqual(both.scores(stories).shape[-1], 200)
        self.assertEqual(whole.real_scores(whole.scores(stories), 200).shape[-1], 200)

    def test_the_program_does_the_arithmetic(self):
        """Also long stories, and a new one after an old one."""
        for seed, sizes in ((5, dict(vocab=200)), (12, dict(vocab=10)), (6, dict(dim=64, heads=4, hidden=80, layers=1, vocab=1700))):
            model, stories = writer(seed, **sizes)
            whole = StoryWriter(model, stories)
            whole.load(Ram(4), 0, 1 << 17, 32768)
            for story, words in ((np.tile(stories[0], 7)[:256], range(256)), (stories[1], range(20))):
                wanted = whole.scores(story[None])[0]
                for position in words:
                    names, scores, _ = whole.step(story[position], position)
                    order = np.argsort(-wanted[position], kind="stable")[:KEPT]
                    np.testing.assert_array_equal(names, order)
                    np.testing.assert_array_equal(scores, wanted[position][order])

    def test_promising_groups(self):
        points = np.array([[-900, -900, 100, 90, 50, 10], [-900, -900, 0, 5, 0, 100]])
        for margin, most, rows, wanted in ((10, 6, points[:1], [0, 1, 2, 3]), (9, 6, points[:1], [0, 1, 2]), (10, 6, points, [0, 1, 2, 3, 5]),
                                           (1000, 6, points, [0, 1, 2, 3, 4, 5]), (1000, 4, points[:1], [0, 1, 2, 3])):
            self.assertEqual(promising(rows, 2, margin, most).tolist(), wanted)

    def test_words_in_groups(self):
        """The guide saves most of the work and still finds the best word, and the program does the same."""
        model, stories = writer(6, dim=64, heads=4, hidden=80, layers=1, vocab=1700)
        groups = in_groups(model, stories)
        self.assertEqual(sorted(groups["order"]), list(range(len(groups["order"]))))
        whole = StoryWriter(model, stories, groups=groups)
        whole.load(Ram(4), 0, 1 << 17, 32768)
        for share, least in ((0, 0.3), (0.5, 0.95)):        # margins, as shares of the usual distance between groups
            read, found, looked = whole.story(), [], []
            for position, word in enumerate(stories[0, :20]):
                scores = read(word)
                guide = read.guide[groups["always"]:]
                whole.margin = int(share * (guide.max() - guide.min()))
                (names, wanted), = whole.best([scores], [read.guide], whole.most_groups)
                best, points, _ = whole.step(word, position)
                np.testing.assert_array_equal(best, names)
                np.testing.assert_array_equal(points, wanted)
                found.append(names[0] == np.argmax(scores))
                looked.append(len(promising(read.guide, groups["always"], whole.margin, whole.most_groups)))
            self.assertGreater(np.mean(found), least)
            self.assertLess(np.mean(looked), 0.9 * len(groups["guide"]))
        with self.assertRaises(ValueError):
            StoryWriter(writer(4, vocab=200)[0], stories % 200, groups=groups)

    def test_too_big(self):
        model, stories = writer()
        whole = StoryWriter(model, stories)
        for settings in (dict(weight_bytes=1 << 15), dict(memory_bytes=2048), dict(ram_at=3)):
            with self.assertRaises(ValueError):
                whole.load(Ram(4), **settings)

    @unittest.skipUnless(TOOLS.exists(), "needs OSS CAD Suite")
    def test_circuits(self):
        """Single words from a story, each with everything that the chip remembers by then."""
        model, stories = writer(7, vocab=200)
        whole = StoryWriter(model, stories)
        whole.load(Ram(4), 0, 1 << 17, 32768)
        jobs, engine = [], whole.machine
        for position in range(70):
            word = int(stories.reshape(-1)[position])
            whole.program[0] = assemble(f"SET r5, {position}", 16)[0]
            engine.write(whole.places["X"], whole.numbers[word].astype(np.int32))
            engine.write(whole.places["ANGLES"], whole.angles[position])
            before = list(whole.program), engine.data.copy(), engine.weights.copy()
            ticks = engine.run(whole.program).total_ticks
            if position in (0, 3, 16, 69):
                jobs.append((before, engine.data.copy(), ticks))

        def check(job):
            before, after, ticks = job
            (memory, circuit_ticks, error), = circuits(*before, 1, False, 16, (whole.ram, 0, -(-whole.ram_end // 4) * 4))
            self.assertFalse(error)
            np.testing.assert_array_equal(memory, after)
            self.assertEqual(circuit_ticks, ticks)
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(check, jobs))

    @unittest.skipUnless(TOOLS.exists(), "needs OSS CAD Suite")
    def test_the_whole_chip(self):
        """The processor and the AI engine write stories together: one, or up to four at once."""
        rng = np.random.default_rng(8)
        model, stories = writer(8, strangers=130, vocab=200)
        pieces = [b""] * 3 + [bytes(rng.integers(97, 123, int(n)).tolist()) for n in rng.integers(1, 7, 197)]
        openings, seeds = [[1, 20, 199, 50], [1, 7], [1, 9, 8, 7, 6, 5], [1]], [9, 0xFEDCBA98, 3, 4]
        big, more = writer(8, vocab=1000)
        many = [b""] * 3 + [bytes(rng.integers(97, 123, int(n)).tolist()) for n in rng.integers(1, 7, 997)]
        for teams, groups, shelves in ((1, ([0], [1]), 0), (4, ([0, 1, 2, 3], [2], [3, 0, 1]), 0), (4, ([0, 1, 2, 3], [2], [3, 0, 1]), 1)):
            if shelves:
                # Few groups are promising, and sometimes still more than may be: then the margin shrinks.
                with mock.patch("chip.writer.MOST_GROUPS", 8):
                    chip = StoryT2(big, many, more, "test_story_groups", heat=5, teams=teams, groups=in_groups(big, more), **SMALL)
            else:
                chip = StoryT2(model, pieces, stories, f"test_story_{teams}", heat=12, teams=teams, **SMALL)
            rubbish = rng.integers(0, 2**32, (chip.writer.machine.weight_bytes // 64, 16), dtype=np.uint32)
            for i, bank in enumerate(rubbish.T):    # left by another program
                for name in [f"weights_{i:x}"] + [f"weights_{i:x}_{t}" for t in range(1, teams)]:
                    chip._hex(name, bank.tolist(), len(bank), 0)
            for group in groups:
                given = [openings[i] for i in group], 24, [seeds[i] for i in group]
                texts, words, _ = chip.tell_many_in_python(*given)
                self.assertGreater(max(len(set(w)) for w in words), 6)
                self.assertEqual(chip.tell_many_in_python(*given, engine=True)[:2], (texts, words))
                told = chip.tell_many(*given)
                self.assertEqual(told[0], texts)
                if teams == 1:         # the simulator without a C compiler does the same
                    chip.use_c = False
                    self.assertEqual(chip.tell_many(*given), told)
                    chip.use_c = None
            if shelves:                # the first story ends early, and then it must not choose groups any more
                given = [[1, 47, 199, 50], [1, 34], [1, 36, 8, 7, 6, 5], [1, 327]], 40, [36, 0xFEDCBA98, 30, 31]
                texts, words, _ = chip.tell_many_in_python(*given)
                self.assertLess(len(words[0]), 30)
                self.assertEqual(chip.tell_many(*given)[0], texts)
            for wrong in (([], 24, []), ([[1]] * (teams + 1), 24, [1] * (teams + 1)), ([[]], 24, [1]), ([[1]], 24, [0])):
                with self.assertRaises(ValueError):
                    chip.tell_many(*wrong)


if __name__ == "__main__":
    unittest.main()
