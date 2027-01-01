"""Checks that the parts of Sillu Neo that have no work really sleep."""
import unittest

from games import Run
from hardware.soc_t2 import FULL
from hardware.verilog import TOOLS
from measure_sleep import count
from tell_story import story_chip


@unittest.skipUnless(TOOLS.exists(), "needs OSS CAD Suite")
class SleepTests(unittest.TestCase):
    """Nobody would see it in the pictures or answers if a part stayed awake. So count clocks."""

    def check(self, chip, waiting_bits, playing_bits):
        waits = count(chip, [0], 60000, 10000)
        self.assertLess(sum(waits.clocked.values()), waiting_bits, dict(waits.clocked))
        for part in ("engine", "engine.team", "drawing", "drawing.the_painter", "drawing.the_mover", "monitor"):
            self.assertLess(waits.clocked[part], 10, part)
        plays = count(chip, [0, 16, 32] + [0] * 200, 60000, 20000)
        self.assertLess(sum(plays.clocked.values()), playing_bits, dict(plays.clocked))
        self.assertGreater(plays.changed["drawing.the_painter"], 100)       # it really draws
        for part in ("engine", "engine.team", "monitor"):       # the game asks the AI now and then
            self.assertLess(plays.clocked[part], 20, part)
        return waits, plays

    def test_light_chip(self):
        self.check(Run(), 150, 4000)          # its sound counts in every tick

    def test_full_chip(self):
        waits, plays = self.check(Run(**FULL), 120, 9500)
        for part in ("engine.helpers", "engine.smart"):
            self.assertLess(waits.clocked[part] + plays.clocked[part], 10, part)

    def test_teams_without_a_story(self):
        """One story keeps one AI team busy. The other three must not work along."""
        chip, pieces = story_chip(name="sleep_test")
        result = count(chip, chip._request([pieces.encode("Once")], 30, [1]), 400000, 300000, 1)
        self.assertGreater(result.changed["engine.team"], 100)              # it really writes
        self.assertEqual(sorted(result.teams), [0, 1, 2, 3])
        self.assertGreater(result.teams[0], 500)
        for team in (1, 2, 3):                                              # of 3,528 bits
            self.assertLess(result.teams[team], 20, team)
        for part in ("drawing", "drawing.the_painter", "drawing.the_mover", "monitor"):
            self.assertLess(result.clocked[part], 10, part)


if __name__ == "__main__":
    unittest.main()
