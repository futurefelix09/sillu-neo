"""Checks the whole Sillu Neo: it reads a picture with AI, then draws the right cubes."""
import unittest
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from chip.engine import for_fast_engine
from chip.half import half_size
from digits.image_model import fold
from graphics.gpu import Gpu, turning
from graphics.shapes import cube
from hardware.graphics import shape_words
from hardware.pocket import translate
from hardware.riscv import assemble_riscv
from hardware.soc_t2 import T2Board, T2Chip, python_picture
from hardware.verilog import TOOLS
from tests.test_images import random_model
from tests.test_soc import small_model

SMALL = dict(ticks_per_bit=8, size=(64, 48), frames=2)

# Two lists of commands take turns. The number that is sent says how many triangles that
# fill the picture will be drawn: with 0 the processor is slower, with 15 the drawing is.
TWO_LISTS = """
def main():
    home = 0
    while True:
        key = receive()
        GRAPHICS[home] = 1
        GRAPHICS[home + 1] = key * 66051
        GRAPHICS[home + 2] = 255 - key
        at = home + 3
        for i in range(key & 15):
            GRAPHICS[at] = 3
            GRAPHICS[at + 1] = 0
            GRAPHICS[at + 2] = 2000
            GRAPHICS[at + 3] = 2000 << 16
            GRAPHICS[at + 4] = (900 + i) << 16 | 900 + i
            GRAPHICS[at + 5] = 65535 << 16 | 900 + i
            GRAPHICS[at + 6] = 255
            GRAPHICS[at + 7] = key * 257 + i * 2048
            at += 8
        GRAPHICS[at] = 0
        start_drawing(home)
        home = 512 - home
        send(46)
"""


@unittest.skipUnless(TOOLS.exists(), "needs OSS CAD Suite")
class T2Tests(unittest.TestCase):
    def test_sees_and_draws_like_python(self):
        def check(job):
            seed, painters = job
            model, pictures = small_model(seed)
            scores = model.run(pictures)[0]
            order = np.sort(scores, axis=1)
            margin = order[:, -1] - order[:, -2]
            unsure = int(np.percentile(margin, 30))
            correct = ["?" if m < unsure else str(s.argmax()) for m, s in zip(margin, scores)]
            chip = T2Chip(model, f"test_t2_{seed}", unsure=unsure, painters=painters, **SMALL)
            results = chip.read(pictures)
            for one, other in zip(results[:2], chip.read(pictures[:2], fast=False)):  # Icarus agrees
                self.assertEqual([one[k] for k in ("answer", "ticks", "dots", "draw_ticks")],
                                 [other[k] for k in ("answer", "ticks", "dots", "draw_ticks")])
                self.assertTrue(np.array_equal(one["pictures"], other["pictures"]))
            self.assertEqual([r["answer"] for r in results], correct)
            for r in results:
                self.assertEqual(r["dots"], "..")
                self.assertEqual(len(r["pictures"]), 2)
                for frame, (depth, colour) in enumerate(r["pictures"]):
                    python = python_picture(r["answer"], frame, 2, SMALL["size"], painters)
                    self.assertTrue(np.array_equal(depth, python.depth))
                    self.assertTrue(np.array_equal(colour, python.colour))
            return set(correct)

        with ThreadPoolExecutor(3) as pool:
            seen = set().union(*pool.map(check, [(0, 8), (1, 4), (2, 8), (5, 8), (6, 2)]))
        self.assertIn("?", seen)
        self.assertGreater(len(seen), 5)

    def test_reads_with_image_layers(self):
        """The processor must fold the picture in the way that image layers need."""
        model, *_ = random_model(3)
        rng = np.random.default_rng(3)
        pictures = rng.integers(0, 128, (5, 196), dtype=np.int8)
        scores = model.scores(fold(pictures, 14))
        self.assertFalse(np.array_equal(scores.argmax(axis=1), model.scores(pictures).argmax(axis=1)))
        small = half_size(model)            # also with weights of 4 bits
        for name, one in (("test_t2_images", model), ("test_t2_half", small)):
            results = T2Chip(one, name, **SMALL).read(pictures)
            self.assertEqual([r["answer"] for r in results],
                             [str(n) for n in one.scores(fold(pictures, 14)).argmax(axis=1)])

    def test_processor_reads_the_graphics_memories(self):
        """And drawing and AI can run at the same time."""
        firmware = """
            li s2, 0x40000000
            li s3, 0x50000000
            li s4, 0x60000000
            lw t0, 0(s2)            # wait for the camera's first byte
            li t1, 0x12345641
            sw t1, 2000(s3)
            lw a1, 2000(s3)         # "A"
            jal ra, send
            li t1, 2
            sw t1, 12(s3)           # draw one cube
            li t2, 0x5400
            sw t2, 64(s3)
            lw t2, 64(s3)
            addi t2, t2, 0
            sw s4, 0(s4)            # start drawing, then the AI engine
            li s1, 0x30000000
            sw s1, 0(s1)
            lw a1, 0(s1)            # 1 = the AI finished without an error
            addi a1, a1, 65         # "B"
            jal ra, send
            lw a1, 0(s4)            # 1 = the drawing is finished
            addi a1, a1, 66         # "C"
            jal ra, send
            li t0, 0x70000000
            lw t1, 0(t0)            # the first pixel has the top background colour
            li t2, 0xFFFF
            and t1, t1, t2
            li t2, 0x0864
            li a1, 68               # "D"
            beq t1, t2, good
            li a1, 69               # "E"
        good:
            jal ra, send
        stop:
            j stop
        send:
            sw a1, 0(s2)
            jalr zero, 0(ra)
        """
        model, pictures = small_model(0)
        chip = T2Chip(model, "test_t2_memory", firmware=assemble_riscv(firmware), ticks_per_bit=16, size=(64, 48),
                      frames=3)
        result = chip.read(pictures[:1, :1])[0]
        self.assertEqual(result["answer"] + result["dots"], "ABCD")
        self.assertEqual(len(result["pictures"]), 1)
        self.assertEqual(result["pictures"][0][1][0, 0], 0x0864)

    def test_answers_right_after_starting(self):
        """The processor asks one tick after it started a part, before that part is busy."""
        model = for_fast_engine(small_model(0)[0])
        score = int(model.run(np.zeros((1, model.sizes[0]), dtype=np.int8))[0][0][0])
        self.assertEqual(model.places[-1], model.places[0])
        words = [score & 0xFFFFFFFF, 0x10 >> 3 << 11 | 0x44 >> 2 << 5 | 0xA0 >> 3]
        firmware = f"""
            li s2, 0x40000000
            li s3, 0x50000000
            li s4, 0x60000000
            li s5, 0x70000000
            li s6, {0x20000000 + model.places[-1]}
            li s1, 0x30000000
            li t1, 1                # a picture with only a background
            sw t1, 0(s3)
            li t1, 0x1044A0
            sw t1, 4(s3)
            sw t1, 8(s3)
            sw zero, 12(s3)
            li a1, 80
            li a2, 81
            lw t0, 0(s2)
            sw zero, 0(s1)          # twice, because at first it has never been finished
            lw t0, 0(s1)
            sw zero, 0(s6)          # the scores come where the inputs were
            sw zero, 4(s6)
            sw zero, 8(s6)
            sw zero, 12(s6)
            sw zero, 0(s1)
            lw t0, 0(s1)
            lw s7, 0(s6)
            sw zero, 0(s4)
            lw s8, 0(s5)
            sw a1, 0(s2)            # "P", and "Q" right after it
            sw a2, 0(s2)
            addi a0, s7, 0
            jal ra, show
            addi a0, s8, 0
            jal ra, show
        stop:
            j stop
        show:
            addi t2, zero, 8
        next:
            andi t1, a0, 15
            addi t1, t1, 97
            sw t1, 0(s2)
            srli a0, a0, 4
            addi t2, t2, -1
            bne t2, zero, next
            jalr zero, 0(ra)
        """
        chip = T2Chip(model, "test_t2_starting", firmware=assemble_riscv(firmware), **SMALL)
        expected = "PQ" + "".join(chr(97 + (w >> 4 * i & 15)) for w in words for i in range(8))
        self.assertNotEqual(score, 0)
        for fast in (True, False):
            said = chip.talk([1], 1, len(expected), fast)[0]
            self.assertEqual("".join(a for a, _ in said), expected)

    def test_a_problem_in_the_ai_engine_is_reported(self):
        model, pictures = small_model(0)
        model = for_fast_engine(model)
        model.program = [0x30000000]        # not a command
        chip = T2Chip(model, "test_t2_problem", **SMALL)
        for fast in (True, False):
            self.assertEqual([a for a, _ in chip.talk(pictures[0].tolist(), 16, 1, fast)[0]], ["E"])

    def test_two_lists_take_turns(self):
        keys = [15, 15, 0, 0, 31, 47, 0, 63, 79, 1, 95, 2, 111, 0, 0, 0, 127, 15]
        board = T2Board("test_t2_lists", translate(TWO_LISTS)[0], [0], size=(64, 48), ticks_per_bit=4)
        fast, slow = (board.talk(keys, 1, 1, fast) for fast in (True, False))
        self.assertEqual(fast[:2], slow[:2])
        self.assertEqual(len(fast[2]), len(keys))
        for key, ticks, one, other in zip(keys, fast[1], fast[2], slow[2], strict=True):
            python = Gpu(64, 48, 8)
            python.clear((key,) * 3 if key == 0 else (key, key * 2, key * 3), (0, 0, 255 - key))
            for i in range(key & 15):
                colour = key * 257 + i * 2048
                python.triangle(np.array([[0, 0], [2000, 0], [0, 2000]]), np.array([900 + i] * 3),
                                np.array([255] * 3), (colour >> 16, colour >> 8 & 255, colour & 255))
            for depth, seen in (one, other):
                self.assertTrue(np.array_equal(seen, python.colour), key)
                self.assertTrue(np.array_equal(depth, python.depth), key)
            self.assertLess(abs(ticks - python.ticks), 10)

    def test_each_list_must_say_how_shapes_are_turned(self):
        """The second list starts with a shape "turned like the one before", and there is none.
        So nothing of it is drawn, also not what follows. The next list works again."""
        shape = cube()
        words, middle = shape_words(shape, 200)
        turn = turning(20, 30, 0).reshape(-1).tolist()
        numbers = [200, len(shape[0]), middle, len(shape[2])]
        right, wrong = [1, 0x102030, 0x405060, 2, *numbers, *turn, 0, 0, 5 * 4096, 0], \
                       [1, 0x102030, 0x405060, 6, *numbers, 0, 0, 5 * 4096, 6, *numbers, 0, 0, 4 * 4096, 0]
        memory = [*right, *[0] * (100 - len(right)), *wrong, *[0] * (100 - len(wrong)), *words]
        text = """
def main():
    while True:
        start_drawing(receive())
        send(46)
"""
        board = T2Board("test_t2_turned", translate(text)[0], memory, size=(64, 48))
        full = Gpu(64, 48)
        full.clear((16, 32, 48), (64, 80, 96))
        empty = full.colour.copy()
        full.draw(shape, turning(20, 30, 0), (0, 0, 5))
        for fast in (True, False):
            seen = board.talk([0, 100, 0, 100, 100, 0], 1, 1, fast)[2]
            self.assertEqual(len(seen), 6)
            for start, (_, colour) in zip([0, 100, 0, 100, 100, 0], seen):
                self.assertTrue(np.array_equal(colour, empty if start else full.colour))

    def test_who_waits_for_a_drawing(self):
        """Writing commands does not. Looking at the picture does, and so does reading them."""
        text = """
def main():
    receive()
    for i in range(3, 160):
        GRAPHICS[i] = 0
    GRAPHICS[0] = 1
    GRAPHICS[1] = 65793 * 200
    GRAPHICS[2] = 0
    start_drawing(0)
    for i in range(10):
        GRAPHICS[200 + i] = 70 + i
    send(46)
    send(65 + (PIXELS[0] & 31))
    start_drawing(0)
    send(GRAPHICS[203])
"""
        board = T2Board("test_t2_waits", translate(text)[0], [0], size=(320, 240), ticks_per_bit=4)
        for fast in (True, False):
            said, drawn, _ = board.talk([1], 1, 3, fast)
            self.assertEqual("".join(a for a, _ in said), "." + chr(65 + (200 >> 3)) + "I")
            self.assertGreater(min(drawn), 240)
            self.assertGreater(said[1][1], 4000)        # it waited for the picture
            self.assertGreater(said[2][1], 180)

    def test_far_memories_right_after_each_other(self):
        """Requests to the AI engine and the graphics part go through a mailbox. Nothing may
        get lost or mixed up in it, and each place of the picture must be the right one."""
        spots = [(0, 0), (31, 23), (32, 23), (39, 24), (63, 47), (8, 30), (25, 17)]
        text = f"""
def main():
    receive()
    for i in range(8):
        AI[i] = 70 + i
        GRAPHICS[200 + i] = 80 + i
    for i in range(7):
        send(AI[i])
        send(GRAPHICS[200 + i])
        AI[i] = GRAPHICS[201 + i] + AI[i + 1]
        send(AI[i] - 80)
    start_drawing(0)
""" + "".join(f"""
    dot = PIXELS[{y * 1024 + x}]
    for i in range(8):
        send(97 + (dot & 15))        # small letters: a big E ends the talk
        dot = dot >> 4
""" for x, y in spots)
        shape, turn = cube(), turning(20, 30, 0)
        words, middle = shape_words(shape, 40)
        memory = [1, 0x102030, 0x405060, 2, 40, len(shape[0]), middle, len(shape[2]),
                  *turn.reshape(-1).tolist(), 0, 0, 5 * 4096, 0]
        memory += [0] * (40 - len(memory)) + list(words)
        python = Gpu(64, 48)
        python.clear((16, 32, 48), (64, 80, 96))
        python.draw(shape, turn, (0, 0, 5))
        expected = "".join(chr(70 + i) + chr(80 + i) + chr(72 + 2 * i) for i in range(7))
        for x, y in spots:
            dot = int(python.depth[y, x]) << 16 | int(python.colour[y, x])
            expected += "".join(chr(97 + (dot >> 4 * i & 15)) for i in range(8))
        board = T2Board("test_t2_far", translate(text)[0], memory, size=(64, 48))
        for fast in (True, False):
            said = board.talk([1], 1, len(expected), fast)[0]
            self.assertEqual("".join(a for a, _ in said), expected)

    def test_a_lost_byte_is_reported(self):
        # The camera must wait for the last dot. This one sends the next picture too early.
        model, pictures = small_model(0)
        # It cannot listen while it sends, so its last byte must be quicker than the answer.
        chip = T2Chip(model, "test_t2_early", **{**SMALL, "ticks_per_bit": 2})
        chip.frames = 0             # the test camera does not wait, the chip still draws 2
        said = "".join(r["answer"] for r in chip.read(pictures[:6]))
        self.assertRegex(said, r"^\d\.\.E$")

    def test_needs_ten_answers(self):
        rng = np.random.default_rng(0)
        from chip import compile_model
        model = compile_model([(rng.standard_normal((16, 4)), None)],
                              rng.integers(0, 128, (12, 16), dtype=np.int8), grid_size=4,
                              one_at_a_time=True)
        with self.assertRaisesRegex(ValueError, "10 outputs"):
            T2Chip(model, "test_t2_four")


if __name__ == "__main__":
    unittest.main()
