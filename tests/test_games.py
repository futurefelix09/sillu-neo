"""Checks the games: the circuits and normal Python must give the same pictures."""
import unittest
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from games import GAMES, pilot
from hardware.verilog import TOOLS


def follow(count):
    """A player for SILLU BRICKS: the bat follows the ball."""
    left = [count]

    def key(names):
        left[0] -= 1
        if left[0] < 0:
            return None
        away = names["ball_x"] - names["bat"]
        return 16 if not names["flying"] else 1 if away < -900 else 2 if away > 900 else 0
    return key


def play_run(seed, ai, limit):
    """How many pictures one game of SILLU RUN takes."""
    count = [0]

    def key(names):
        count[0] += 1
        if count[0] == 1:
            names["seed"] ^= seed * 7919
            return 0
        if count[0] == 2:
            return 16 | 32 * ai
        return None if names["over"] or count[0] > limit else 0
    GAMES["run"]().in_python(key, draw=False)
    return count[0]


class GameTests(unittest.TestCase):
    @unittest.skipUnless(TOOLS.exists(), "needs OSS CAD Suite")
    def test_circuits_and_python_draw_the_same_games(self):
        rng = np.random.default_rng(0)
        # A person who presses anything, and in SILLU RUN also the AI.
        any_key = [0, 0, 16] + rng.choice([0, 1, 2, 4, 16], 60).tolist()
        jobs = [("run", any_key), ("run", [0, 16, 32] + [0] * 60), ("bricks", any_key)]

        def check(job):
            name, keys = job
            game = GAMES[name]()
            seen, drawn, each = game.film(keys)
            expected, _ = game.in_python(keys)
            self.assertEqual(len(seen), len(keys))
            for (depth, colour), ticks, python in zip(seen, drawn, expected, strict=True):
                self.assertTrue(np.array_equal(colour, python.colour))
                self.assertTrue(np.array_equal(depth, python.depth))
                if python is not expected[0]:
                    self.assertLess(abs(ticks - python.ticks), 10)
            # The processor asks for the first picture while the stamps are still being wiped
            # for the first time (one tick per group of pixels), so that one waits a little.
            self.assertLess(-10, drawn[0] - expected[0].ticks)
            self.assertLess(drawn[0] - expected[0].ticks, 320 * 240 // 8)
            # The processor works while the picture before is drawn, and it needs less time.
            # So the drawing alone decides how long a picture takes.
            self.assertLess(np.mean(each[10:]), 1.03 * np.mean(drawn[10:]))
            return seen
        for name in GAMES:  # build one simulator for each game first
            GAMES[name]().turbo()
        with ThreadPoolExecutor(3) as pool:
            person, ai, _ = pool.map(check, jobs)
        self.assertFalse(np.array_equal(person[-1][1], ai[-1][1]))

    @unittest.skipUnless(TOOLS.exists(), "needs OSS CAD Suite")
    def test_the_slow_simulator_agrees(self):
        game = GAMES["run"]()
        keys = [0, 16 | 32, 0]
        fast, slow = game.film(keys), game.film(keys, fast=False)
        self.assertEqual(fast[1:], slow[1:])
        self.assertTrue(np.array_equal(np.array(fast[0]), np.array(slow[0])))

    def test_the_game_shows_the_ai_what_it_was_trained_on(self):
        game, moments = GAMES["run"](), []
        real = game.pilot.run

        def spy(inputs):
            moments.append((inputs[0].copy(), dict(here)))
            return real(inputs)
        here = {}

        def key(names):
            if len(moments) > 200 or names["over"] and len(moments):
                return None
            here.update({k: names[k] for k in ("first", "front", "speed", "lane", "height")},
                        things=list(names["things"]))
            return 48 if names["over"] else 0
        game.pilot.run = spy
        game.in_python(key, draw=False)
        self.assertGreater(len(moments), 200)
        for inputs, m in moments:
            away, row = m["front"] - pilot.PLAYER, m["first"]
            if away <= 0:
                away, row = away + pilot.SPACE, row + 1
            things = np.array([m["things"][(row + i) % 8 * 3:][:3] for i in range(3)])[None]
            seen = pilot.see(things, *(np.array([v]) for v in (away, m["speed"], m["lane"], m["height"] == 0)))
            self.assertEqual(inputs.tolist(), seen[0].tolist())

    def test_games_use_the_short_commands(self):
        """Each shape that is turned like the one before says so, and letters are sprites.
        Every shape must still be turned as the game wanted at that moment."""
        for name in GAMES:
            game, lists, wanted, found = GAMES[name](), [], [], []
            keys = iter([0, 16, 32] + [0] * 30)
            game.python_drawing = lambda words, at: lists.append((words, at))

            def key(names):
                if not lists:                   # the first time: listen to every shape
                    real = names["shape"]
                    names["shape"] = lambda *a: (wanted.append(list(names["turned"])), real(*a))
                return next(keys, None)
            game.in_python(key)
            self.assertEqual(len(lists), 33)
            count = dict.fromkeys((1, 2, 3, 5, 6, 7), 0)
            for words, at in lists:
                turn = None
                while words[at] & 3:
                    kind = words[at] & 7
                    count[kind] += 1
                    if kind == 2:
                        turn = words[at + 5:at + 14]
                    if kind in (2, 6):
                        found.append(turn)
                    at += {1: 3, 2: 17, 3: 8, 5: 3, 6: 8, 7: 3}[kind]
            self.assertEqual(found, wanted, name)
            self.assertGreater(count[6], 3 * count[2], name)
            self.assertGreaterEqual(count[7], 5 * len(lists), name)
            self.assertEqual(count[3], 0, name)
            self.assertEqual(count[5], len(lists) if name == "run" else 0, name)     # the grass

    def test_a_program_cannot_disturb_a_drawing(self):
        """The Python version notices if a game writes where the chip may still be reading."""
        for wrong, right in (("home = home", "home = LIST_WORDS - home"),
                             ("GRAPHICS[p] = 1\n    GRAPHICS[p + 1472] = top", "GRAPHICS[p] = 1\n    GRAPHICS[p + 1] = top")):
            game = GAMES["bricks"]()
            self.assertEqual(game.text.count(right), 1)
            game.text = game.text.replace(right, wrong)
            with self.assertRaises(IndexError):
                game.in_python([0, 0, 0], draw=False)

    def test_the_ai_plays_much_better_than_nobody(self):
        ai = [play_run(seed, True, 1500) for seed in range(6)]
        nobody = [play_run(seed, False, 1500) for seed in range(6)]
        self.assertGreater(np.median(ai), 5 * np.median(nobody), (ai, nobody))

    def test_a_good_player_finishes_a_wall(self):
        names = GAMES["bricks"]().in_python(follow(6000), draw=False)[1]
        self.assertGreaterEqual(names["level"], 1)
        self.assertGreater(int("".join(map(str, names["points"]))), 100)


if __name__ == "__main__":
    unittest.main()
