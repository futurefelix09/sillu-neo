"""Checks the parts of Sillu Neo that talk to the world outside: screen, sound, flash chip, time."""
import re
import unittest

import numpy as np

from games import Bricks, Console, Run
from graphics.gpu import Gpu, turning
from graphics.shapes import cube
from hardware.graphics import shape_words
from hardware.loader import LOADER_WORDS, flash_contents, loader_memory
from hardware.pocket import translate
from hardware.riscv import assemble_riscv
from hardware.soc_t2 import T2Board
from hardware.sound import NOISE, SAW, SQUARE, TRIANGLE, Voices, note
from hardware.verilog import BUILD, HERE, TOOLS, run_tool
from tests.test_t2 import TWO_LISTS

# A tiny monitor: a picture of 64x48 is shown 2 times bigger. Good for the slow simulator.
TINY = {"SEEN_X": 144, "FRONT_X": 3, "SYNC_X": 5, "BACK_X": 7, "SEEN_Y": 112, "FRONT_Y": 2, "SYNC_Y": 3, "BACK_Y": 60}

# The same picture fills this one completely, and there is hardly any break.
FULL = {"SEEN_X": 64, "FRONT_X": 8, "SYNC_X": 8, "BACK_X": 16, "SEEN_Y": 48, "FRONT_Y": 1, "SYNC_Y": 2, "BACK_Y": 3}


def on_monitor(colour, monitor, scale):
    """What the monitor should show for this picture."""
    big = np.repeat(np.repeat(colour, scale, axis=0), scale, axis=1)
    all_dots = np.zeros((monitor["SEEN_Y"], monitor["SEEN_X"]), dtype=int)
    y, x = (monitor["SEEN_Y"] - big.shape[0]) // 2, (monitor["SEEN_X"] - big.shape[1]) // 2
    all_dots[y:y + big.shape[0], x:x + big.shape[1]] = big
    return all_dots


@unittest.skipUnless(TOOLS.exists(), "needs OSS CAD Suite")
class ScreenTests(unittest.TestCase):
    def check_order(self, shown, pictures, monitor, scale):
        """Each picture on the monitor is a complete one, and they come in the right order."""
        wanted = [on_monitor(colour, monitor, scale) for _, colour in pictures]
        black, at, found = np.zeros_like(wanted[0]), -1, []
        for dots in shown:
            if at < 0 and np.array_equal(dots, black):
                continue
            while at < 0 or not np.array_equal(dots, wanted[at]):
                at += 1
                self.assertLess(at, len(wanted), "a picture on the monitor is wrong")
            found.append(at)
        return found

    def test_never_shows_half_a_picture(self):
        program = translate(TWO_LISTS)[0]
        # At 120 MHz the monitor must see no difference: three ticks for each dot.
        for painters, size, mhz in ((8, (64, 48), 40), (2, (16, 48), 40), (4, (32, 48), 40), (8, (64, 48), 120)):
            board = T2Board(f"test_screen_{painters}_{mhz}", program, [0], size=size, ticks_per_bit=4,
                            painters=painters, monitor=TINY, mhz=mhz)
            keys = [15, 0, 31, 2, 47, 1, 79, 95, 5, 111]
            fast, slow = (board.connected(keys, 1, 1, fast, screen=True, rest=1500 * mhz) for fast in (True, False))
            self.assertEqual((fast.said, fast.drawn), (slow.said, slow.drawn))
            self.assertTrue(np.array_equal(fast.shown, slow.shown))
            found = self.check_order(fast.shown, fast.seen, TINY, 2)
            self.assertEqual(found[-1], len(keys) - 1)
            self.assertGreater(len(set(found)), 7)
            for key, (_, colour) in zip(keys, fast.seen, strict=True):
                python = Gpu(*size, painters)
                python.clear((key,) * 3 if key == 0 else (key, key * 2, key * 3), (0, 0, 255 - key))
                if key & 15 == 0:
                    self.assertTrue(np.array_equal(colour, python.colour))

    def test_two_pictures_in_memory(self):
        """One is shown while the next is drawn. So a drawing can take much longer than the break."""
        program = translate(TWO_LISTS)[0]
        keys = [15, 16, 31, 2, 47, 33, 95, 48]
        for painters, monitor, scale in ((16, FULL, 1), (32, FULL, 1), (8, TINY, 2)):
            board = T2Board(f"test_two_{painters}_{scale}", program, [0], size=(64, 48), ticks_per_bit=4,
                            painters=painters, monitor=monitor, kept=2)
            rest = 3 * sum(v for k, v in monitor.items() if k[-1] == "X") * sum(v for k, v in monitor.items() if k[-1] == "Y")
            fast = board.connected(keys, 1, 1, screen=True, rest=rest)
            slow = board.connected(keys[:4], 1, 1, False, screen=True, rest=rest) if monitor is FULL else fast
            count = len(slow.said)
            self.assertEqual((fast.said[:count], fast.drawn[:count]), (slow.said, slow.drawn))
            count = len(slow.shown) - 3 if monitor is FULL else len(slow.shown)
            self.assertTrue(np.array_equal(fast.shown[:count], slow.shown[:count]))
            for (d, c), (e, f) in zip(fast.seen, slow.seen):
                self.assertTrue(np.array_equal(d, e) and np.array_equal(c, f))
            found = self.check_order(fast.shown, fast.seen, monitor, scale)
            self.assertEqual(found[-1], len(keys) - 1)
            self.assertGreaterEqual(set(found), set(range(len(keys))))      # none is left out
            one = T2Board(f"test_one_{painters}_{scale}", program, [0], size=(64, 48), ticks_per_bit=4,
                          painters=painters, monitor=monitor).connected(keys, 1, 1)
            for (d, c), (e, f) in zip(fast.seen, one.seen, strict=True):
                self.assertTrue(np.array_equal(d, e) and np.array_equal(c, f))
            if monitor is FULL:
                self.assertGreater(max(fast.drawn), 6 * 96)     # longer than the whole break

    def test_slow_drawings_and_clearing_twice(self):
        """A drawing that takes longer than the monitor needs for a whole picture, and lists
        that clear more than once. Only finished pictures are shown, also then."""
        shape = cube()
        words, middle = shape_words(shape, 400)
        turns = [turning(20, 30, 0), turning(50, 10, 0)]
        draw = [[2, 400, len(shape[0]), middle, len(shape[2]), *t.reshape(-1).tolist(), 0, 0, 3 * 4096] for t in turns]
        # For each list: the colours of a CLEAR, then how many cubes.
        lists = [[(0x102030, 0x405060, 25)], [(0x600000, 0x006000, 1), (0x000060, 0x606000, 2)],
                 [(0x203040, 0x203040, 1), (0x700070, 0x007070, 0), (0x101010, 0x909090, 25)]]
        memory, starts, pictures = [], [], []
        words_of = lambda parts: [w for top, bottom, count in parts
                                  for w in [1, top, bottom, *(x for i in range(count) for x in draw[i % 2])]] + [0]
        end = 400 + len(words)
        for parts in lists:
            starts.append(end)
            memory += words_of(parts)
            end = 400 + len(words) + len(memory)
            gpu = Gpu(64, 48, 16)
            for top, bottom, count in parts:
                gpu.clear(*(tuple(c >> s & 255 for s in (16, 8, 0)) for c in (top, bottom)))
                for i in range(count):
                    gpu.draw(shape, turns[i % 2], (0, 0, 3))
            pictures.append(gpu.colour)
        text = "def main():\n    while True:\n        k = receive()\n" + "".join(
            f"        if k == {i}:\n            start_drawing({s})\n" for i, s in enumerate(starts)) + "        send(46)\n"
        board = T2Board("test_two_slow", translate(text)[0], [0] * 400 + words + memory, size=(64, 48), ticks_per_bit=4,
                        painters=16, monitor=FULL, kept=2, graphics_words=4096)
        keys = [1, 0, 2, 1, 1, 0, 2, 2, 0, 1]
        whole = 96 * 54
        result = board.connected(keys, 1, 1, screen=True, rest=3 * whole)
        self.assertGreater(max(result.drawn), whole)
        for key, (_, colour) in zip(keys, result.seen, strict=True):
            self.assertTrue(np.array_equal(colour, pictures[key]))
        self.assertEqual(self.check_order(result.shown, result.seen, FULL, 1)[-1], len(keys) - 1)

    def test_monitor_timing(self):
        """Every signal changes at exactly the tick that the 800x600 standard says."""
        folder = BUILD / "test_screen_timing"
        folder.mkdir(parents=True, exist_ok=True)
        run_tool("iverilog", "-g2005", "-s", "test_screen", "-o", folder / "screen.vvp",
                 HERE / "test_screen.v", HERE / "screen.v")
        found = [line.split() for line in run_tool("vvp", "-n", folder / "screen.vvp").splitlines()
                 if re.fullmatch(r"\d+ [01]{3}", line)]
        tick = np.arange(2 * 1056 * 628)
        x, y = tick % 1056, tick // 1056 % 628
        signals = ((y >= 601) & (y < 605)) * 4 + ((x >= 840) & (x < 968)) * 2 + ((x < 800) & (y < 600))
        changes = np.flatnonzero(np.diff(signals, prepend=0))
        self.assertEqual([(int(t), int(s, 2)) for t, s in found], [(int(t), int(signals[t])) for t in changes])
        self.assertAlmostEqual(40e6 / 1056 / 628, 60, delta=0.5)

    def test_a_real_monitor_picture(self):
        text = "def main():\n    start_drawing(receive())\n    send(46)\n    while True:\n        send(receive())\n"
        board = T2Board("test_screen_real", translate(text)[0], [1, 0xFF0000, 0x0000FF, 0], size=(160, 120))
        result = board.connected([0], 1, 1, screen=True, rest=2 * 1056 * 628)
        self.assertEqual(result.shown.shape[1:], (600, 800))
        self.assertGreaterEqual(len(self.check_order(result.shown, result.seen, board.monitor, 4)), 1)

    def test_late_drawings_and_looking_at_the_picture(self):
        """A drawing that takes too long makes black dots, and the program can ask. And the
        processor can look at pixels while the screen does too."""
        text = """
def main():
    count = receive()
    send(65 + screen())
    at = 3
    for i in range(count):
        GRAPHICS[at] = 3
        GRAPHICS[at + 1] = 0
        GRAPHICS[at + 2] = 2000
        GRAPHICS[at + 3] = 2000 << 16
        GRAPHICS[at + 4] = (900 + i) << 16 | 900 + i
        GRAPHICS[at + 5] = 20 << 24 | 255 << 16 | 900 + i
        GRAPHICS[at + 6] = 20       # darker on one side, so each pixel is different
        GRAPHICS[at + 7] = 0x00FF00
        at += 8
    GRAPHICS[at] = 0
    start_drawing(0)
    sum = 0
    for turn in range(TURNS):
        for y in range(48):
            sum += PIXELS[y << 10 | y] & 0xFFFF
    send(97 + (sum & 15))
    send(97 + (sum >> 4 & 15))
    send(97 + (sum >> 8 & 15))
    send(65 + screen())
"""
        for count, late, mhz in ((3, "B", 40), (100, "D", 40), (3, "B", 120)):
            turns = mhz // 2        # long enough to still look while the monitor shows the rows
            board = T2Board(f"test_screen_late_{mhz}", translate(text, {"TURNS": turns})[0], [1, 0x808080, 0], size=(64, 48),
                            ticks_per_bit=4, monitor=TINY, mhz=mhz)
            fast, slow = (board.connected([count], 1, 5, fast, screen=True, rest=1000 * mhz) for fast in (True, False))
            self.assertEqual(fast.said, slow.said)
            self.assertTrue(np.array_equal(fast.shown, slow.shown))
            said = "".join(a for a, _ in fast.said)
            colour = fast.seen[0][1]
            total = turns * sum(int(colour[y, y]) for y in range(48))
            self.assertEqual(said, "B" + "".join(chr(97 + (total >> s & 15)) for s in (0, 4, 8)) + late)
            right = on_monitor(colour, TINY, 2)
            self.assertTrue(np.array_equal(fast.shown[-1], right))
            if late == "B":         # and all others too, also while the processor looked
                self.assertTrue(all(np.array_equal(dots, right) or not dots.any() for dots in fast.shown))
        without = board.connected([3], 1, 5)
        self.assertEqual(without.said[0][0] + without.said[-1][0], "AA")

    def test_the_game_stays_the_same_with_a_screen(self):
        keys = [0, 16, 32, 0, 0, 0]
        game = Run()
        plain, connected = game.connected(keys, 1, 1), game.connected(keys, 1, 1, screen=True, rest=2 * 1056 * 628)
        for (_, one), (_, other) in zip(plain.seen, connected.seen, strict=True):
            self.assertTrue(np.array_equal(one, other))
        found = self.check_order(connected.shown, connected.seen, game.monitor, 2)
        self.assertEqual(found, sorted(set(found)))         # 60 new pictures each second
        self.assertGreaterEqual(len(found), 5)


@unittest.skipUnless(TOOLS.exists(), "needs OSS CAD Suite")
class SoundTests(unittest.TestCase):
    def check_sound(self, mhz, fast):
        rng = np.random.default_rng(1)
        words = [(0, note(440, 63, 1)), (1, note(330, 50, 2, TRIANGLE, -16)), (2, note(9000, 63, 0, NOISE)),
                 (3, note(15000, 40, 0, SAW, 15)), (2, 0), (0, note(19000, 63, 0, SQUARE, 1)), (1, note(100, 1, 1, SAW))]
        words += [(int(rng.integers(4)), int(rng.integers(1 << 32)) - (1 << 31)) for _ in range(40)]
        words += [(v, note(150, 63, 0, SQUARE)) for v in range(4)]      # the loudest
        words += [(3, note(19500, 63, 0, SQUARE, 15)), (2, note(20, 63, 0, SAW, -16))]  # too high, too low
        # Each note is written in the middle of a turn of 1024 ticks: number 20, 28, 36...
        # The last two come later, so the loudest sound can be heard first.
        when = [8 * i + 20 + 200 * (i >= len(words) - 2) for i in range(len(words))]
        text = f"""
VOICES = {[v for v, _ in words]}
def main():
    receive()
    for i in range({len(words)}):
        while time() < (WHEN[i] << 10) + 300:
            pass
        SOUND[VOICE_LIST[i]] = NOTES[i]
    send(46)
""".replace(f"VOICES = {[v for v, _ in words]}\n", "")
        program = translate(text, {}, {"VOICE_LIST": [v for v, _ in words], "NOTES": [n for _, n in words],
                                       "WHEN": when})[0]
        turns = 8 * len(words) + 520
        board = T2Board(f"test_sound_{mhz}_{fast}", program, [0], size=(64, 48), mhz=mhz)
        result = board.connected([1], 1, 1, fast, listen=True, rest=340 * 1024 * mhz // 40)
        self.assertEqual(result.notes, [(v, n & 0xFFFFFFFF) for v, n in words])
        python, expected = Voices(), [512]              # the first turn has no sound yet
        for turn in range(turns):
            if turn - 1 in when:
                python.play(*words[when.index(turn - 1)])
            expected.append(python.next())
        heard = result.loud.tolist()
        self.assertGreater(len(heard), turns)
        self.assertEqual(heard[:turns], expected[:turns])
        self.assertLess(min(heard), 100)
        self.assertGreater(max(heard), 900)

    def test_sound_like_python(self):
        """A faster clock must not make the notes higher."""
        for mhz in (40, 400):
            self.check_sound(mhz, True)

    def test_sound_in_the_slow_simulator(self):
        self.check_sound(40, False)

    def test_sound_in_the_slow_simulator_with_a_faster_clock(self):
        self.check_sound(80, False)

    def test_notes_end_by_themselves(self):
        for word, seconds in ((note(440, 63, 1), 0.103), (note(440, 63, 15, TRIANGLE), 1.55),
                              (note(440, 20, 0, SAW, -16), 0.076)):
            voices = Voices()
            voices.play(1, word)
            loud = [voices.next() for _ in range(80000)]
            last = max(i for i, n in enumerate(loud) if n != 512)
            self.assertAlmostEqual(last / 39062.5, seconds, delta=0.004)

    def test_pitch(self):
        voices = Voices()
        voices.play(0, note(440, 63, 0))
        loud = np.array([voices.next() for _ in range(39062)]) > 512
        self.assertAlmostEqual(np.count_nonzero(loud[1:] & ~loud[:-1]), 440, delta=1)
        for wrong in (dict(pitch=25000), dict(pitch=100, loud=64), dict(pitch=100, fade=16), dict(pitch=100, slide=16)):
            with self.assertRaises(ValueError):
                note(**wrong)


@unittest.skipUnless(TOOLS.exists(), "needs OSS CAD Suite")
class LoaderTests(unittest.TestCase):
    def test_console_plays_the_same_games(self):
        """One chip loads both games, also after each other. Pictures, sounds and even the
        ticks are the same as on a chip with only that game."""
        console = Console()
        keys = [0, 16, 32, 16, 0, 1, 0, 0, 0, 0, 0, 0]
        for number, game, keys in ((1, Run(), [0, 48] + [0] * 60), (2, Bricks(), keys)):
            alone = game.connected(keys, 1, 1)
            loaded = console.connected(keys, 1, 1, flash=console.flash, choose=[7, number + 16])
            self.assertEqual("".join(a for a, _ in loaded.said), "??" + "." * len(keys))
            self.assertEqual(loaded.notes, alone.notes)
            self.assertGreater(len(loaded.notes), 0)
            self.assertEqual(loaded.drawn[1:], alone.drawn[1:])
            self.assertEqual(loaded.said[-6:], alone.said[-6:])
            for (depth, colour), (depth_2, colour_2) in zip(loaded.seen, alone.seen, strict=True):
                self.assertTrue(np.array_equal(depth, depth_2))
                self.assertTrue(np.array_equal(colour, colour_2))

    def test_slow_reader_loses_nothing(self):
        """The flash chip waits if a program does not take the words."""
        words = [ord(c) * 0x01000001 + 0x5A00 for c in "SILLU"]
        program = assemble_riscv("""
            li s0, 0x90000000
            li s1, 0x40000000
            lw t0, 0(s1)
            li t1, 8
            sw t1, 0(s0)            # the wrong place, so start again in the middle
            lw a0, 0(s0)
            sw zero, 0(s0)
        again:
            li t1, 200
        rest:
            addi t1, t1, -1
            bne t1, zero, rest
            lw a0, 0(s0)
            sw a0, 0(s1)
            srli a0, a0, 24
            sw a0, 0(s1)
            j again
        """)
        for mhz, fast in ((40, True), (40, False), (120, True), (120, False), (400, True), (400, False)):
            board = T2Board(f"test_slow_flash_{mhz}", program, [0], size=(64, 48), mhz=mhz)
            result = board.connected([1], 1, 10, fast, flash=np.array(words, dtype="<u4").tobytes())
            self.assertEqual("".join(a for a, _ in result.said), "SSIILLLLUU")

    def test_damaged_and_missing_programs(self):
        text = "numbers = [0] * 3\ndef main():\n    while True:\n        send(receive() + ADD + numbers[2])\n"
        room = 1024 - LOADER_WORDS

        def program(add):
            return [(0, translate(text, {"ADD": add}, None, room, loader_at=room)[0][:100])]
        flash = bytearray(flash_contents({0: program(1), 3: program(2), 15: program(3)}))
        flash[-20] ^= 4                                     # one wrong bit in the last program
        board = T2Board("test_loader", loader_memory(1024), [0], size=(64, 48))
        for fast in (True, False):
            for choose, said in (([3], "?C"), ([0], "?B"), ([15, 1, 0x43], "?!??C")):
                result = board.connected([65], 1, 1, fast, flash=bytes(flash), choose=choose)
                self.assertEqual("".join(a for a, _ in result.said), said)


if __name__ == "__main__":
    unittest.main()
