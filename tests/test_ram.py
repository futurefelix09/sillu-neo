"""Checks the big RAM outside Sillu Neo, and everything that uses it: the processor, the AI
engine and the loader."""
import unittest

import numpy as np

from chip import compile_model
from chip.engine import FastModel, for_fast_engine
from chip.half import half_size
from chip.ram import Ram, Wires, times
from digits.image_model import fold
from hardware.loader import COMMANDS, flash_contents, loader_memory, ram_pieces
from hardware.pocket import translate
from hardware.soc_t2 import T2Board, T2Chip
from hardware.verilog import TOOLS
from tests.test_images import random_model

SMALL = dict(ticks_per_bit=8, size=(64, 48))
SHOW = """
def show(number):
    for i in range(8):
        send(97 + (number & 15))
        number = number >> 4
"""


def letters(*numbers):
    return "".join(chr(97 + (int(n) >> 4 * i & 15)) for n in numbers for i in range(8))


class RamTests(unittest.TestCase):
    def test_keeps_numbers(self):
        ram = Ram(2048)
        rng = np.random.default_rng(0)
        numbers = rng.integers(0, 256, 3 << 20, dtype=np.uint8)
        for place in (12345, (2048 << 20) - len(numbers)):
            ram.write(place, numbers)
            self.assertTrue(np.array_equal(ram.read(place, len(numbers)), numbers))
        self.assertFalse(ram.read(1 << 30, 100).any())
        self.assertLess(len(ram.chunks), 10)            # the rest takes no room
        for wrong in (lambda: ram.read(-1, 4), lambda: ram.write(2048 << 20, numbers), lambda: Ram(3), lambda: Ram(4096)):
            with self.assertRaises(ValueError):
                wrong()

    def test_speed_and_waiting(self):
        """What is measured must be what LPDDR4 can do: 6.4 GB a second on each of two lanes, less the rests."""
        for mhz, row, step in ((40, 64, 1), (200, 64, 1), (1000, 64, 1), (1000, 16, 1), (200, 64, 2), (1000, 16, 2)):
            wires, asked, got, first = Wires(Ram(1, mhz), row), 0, 0, None
            ticks = 400 * mhz                           # 400 us
            for tick in range(1, ticks):
                taken, row_now = wires.tick(asked * step % 1000)
                asked += taken
                got += row_now is not None
                first = first or (row_now is not None and tick)
            speed = got * row / 400                     # million bytes a second
            best = min(6400 * (3 - step), row * mhz)      # with every second row, only one lane works
            self.assertLess(speed, best)
            self.assertGreater(speed, 0.9 * best)
            self.assertGreaterEqual((first - times(mhz)[3]) * 1000 / mhz, 100)

    def test_fetching_ahead_costs_little(self):
        model, _, inputs = random_model(3, 14, ((3, 8, 1), (3, 20, 2)), 240)
        # With all numbers in use, an engine needs 16 (or 64) bytes of weights in every tick. That is all
        # that the RAM's wires can bring. Weights of half the size leave some time.
        for together, room, model, most in ((4, 4096, model, 1.5), (16, 8192, model, 2), (4, 4096, half_size(model), 1.2),
                                            (16, 8192, half_size(model), 1.2)):
            inside = for_fast_engine(model, together)
            outside = FastModel(model, together, room, Ram(16), 5 << 20, smart=False)
            self.assertTrue(outside.in_ram)
            (a, one), (b, two) = inside.run(inputs[:3]), outside.run(inputs[:3])
            self.assertTrue(np.array_equal(a, b) and np.array_equal(a, model.scores(inputs[:3])))
            self.assertLess(two[0].total_ticks, most * one[0].total_ticks)
            self.assertEqual(two[0].outside_bytes, len(outside.stored))

    def test_smart_fetching_brings_less(self):
        """The same answers, but the weights of inputs that are 0 stay in the RAM."""
        model, _, inputs = random_model(3, 14, ((3, 8, 1), (3, 32, 1)), 240)
        for kind in (model, half_size(model)):
            plain, smart = (FastModel(kind, 16, 16384, Ram(16, 500), 5 << 20, smart) for smart in (False, True))
            self.assertEqual((plain.flows[-1], smart.flows[-1]), (False, True))
            for some in (inputs[:2], inputs[2:3] * 0):
                (a, one), (b, two) = plain.run(some), smart.run(some)
                self.assertTrue(np.array_equal(a, b) and np.array_equal(a, kind.scores(some)))
                self.assertLess(two[0].outside_bytes, 0.8 * one[0].outside_bytes)
                self.assertLess(two[0].total_ticks, one[0].total_ticks)

    def test_layers_after_a_flow(self):
        """Layers with many answers and with few take turns, so FLOW and FETCH do too."""
        rng = np.random.default_rng(5)
        sizes = (196, 128, 512, 16, 256, 10)
        layers = [(rng.standard_normal((a, b)) / a ** 0.5, rng.standard_normal(b) / 10) for a, b in zip(sizes, sizes[1:])]
        inputs = rng.integers(0, 128, (20, 196), dtype=np.int8)
        model = compile_model(layers, inputs, grid_size=4, one_at_a_time=True)
        for kind in (model, half_size(model)):
            inside, outside = FastModel(kind, 16), FastModel(kind, 16, 32768, Ram(16), 3 << 20)
            self.assertEqual(outside.flows, [True, True, False, True, False])
            self.assertTrue(np.array_equal(inside.run(inputs[:3])[0], outside.run(inputs[:3])[0]))

    def test_mistakes_are_noticed(self):
        model, *_ = random_model(3, 14, ((3, 16, 1), (3, 32, 1)))
        with self.assertRaisesRegex(ValueError, "the model needs"):
            FastModel(model, 4, 4096)
        with self.assertRaisesRegex(ValueError, "does not fit in half"):
            FastModel(model, 16, 4096, Ram(1))
        self.assertFalse(FastModel(model, 4, 1 << 20, Ram(1)).in_ram)


@unittest.skipUnless(TOOLS.exists(), "needs OSS CAD Suite")
class RamCircuitTests(unittest.TestCase):
    def both(self, board, *talk, **more):
        """The two simulators must do the same, tick by tick."""
        fast, slow = (board.connected(*talk, use, **more) for use in (True, False))
        self.assertEqual(fast.said, slow.said)
        return "".join(a for a, _ in fast.said)

    def test_processor_uses_the_ram(self):
        text = SHOW + """
def main():
    seed = receive()
    for i in range(40):
        RAM[i * 7] = seed * 305419896 + i
    total = 0
    for i in range(40):
        total = (total << 1) ^ RAM[i * 7]
    show(total)
    RAM[272] = 5                     # it has just read 273, which is in the same row
    show(RAM[272])
    show(RAM[273])
    RAM[262143] = 99                 # the last word of the first megabyte
    RAM[0] = 98
    show(RAM[262143])
    show(RAM[0])
"""
        numbers = [(3 * 305419896 + i) & 0xFFFFFFFF for i in range(40)]
        total = 0
        for n in numbers:
            total = (total << 1 ^ n) & 0xFFFFFFFF
        for together, mhz in ((4, 40), (16, 40), (4, 1000), (16, 520)):
            board = T2Board(f"test_ram_{together}_{mhz}", translate(text)[0], [0], ram_mb=1, mhz=mhz, together=together, **SMALL)
            self.assertEqual(self.both(board, [3], 1, 40), letters(total, 5, numbers[39], 99, 98))

    def test_all_two_gigabytes(self):
        """Each part of 256 MB is another place, up to the very last word."""
        text = SHOW + """
def main():
    receive()
    for part in range(8):
        ram_part(part)
        RAM[0] = 1000 + part
        RAM[67108863] = 2000 + part
    for part in range(8):
        ram_part(7 - part)
        show(RAM[0] * 65536 + RAM[67108863])
"""
        board = T2Board("test_ram_2gb", translate(text)[0], [0], ram_mb=2048, **SMALL)
        said, _, _ = board.talk([1], 1, 64)
        self.assertEqual("".join(a for a, _ in said), letters(*((1007 - p) * 65536 + 2007 - p for p in range(8))))

    def test_ai_and_processor_at_the_same_time(self):
        """The processor reads and writes the RAM while the AI fetches its weights from it."""
        model, _, pictures = random_model(3, 14, ((3, 8, 1), (3, 20, 2)), 240)
        for together, place in ((4, 0), (16, 1 << 20)):
            fast = FastModel(half_size(model), together, {4: 4096, 16: 8192}[together], Ram(4, {4: 40, 16: 500}[together]), place)
            self.assertTrue(fast.in_ram)
            self.assertEqual(fast.flows[-1], together == 16)
            scores, reports = fast.run(pictures[:1])
            count = 100
            text = SHOW + """
def main():
    receive()
    for i in range(49):
        AI[INPUTS + i] = picture[i]
    start_ai()
    total = 0
    for i in range(COUNT):
        RAM[MINE + i] = i * i
        total += RAM[MINE + i] + RAM[FIRST + i] + RAM[FIRST + 8 + i]     # often another half of the same row
    show(wait_for_ai())
    show(total)
    for i in range(49):              # again, and now it has the RAM for itself
        AI[INPUTS + i] = picture[i]
    start_ai()
    show(wait_for_ai())
    for i in range(6):
        show(AI[SCORES + i * 7])
"""
            words = translate(text, {"INPUTS": fast.places[0] // 4, "SCORES": fast.places[-1] // 4, "MINE": place // 4 + (1 << 17),
                                     "FIRST": place // 4, "COUNT": count}, {"picture": pictures[0].view("<u4").tolist()})[0]
            board = T2Board(f"test_ram_ai_{together}", words, [0], fast, ram_mb=4, ram=fast.machine.ram, ram_at=place,
                            together=together, commands=256, weight_bytes=len(fast.machine.weights), **SMALL)
            total = sum(i * i for i in range(count)) + sum(int(fast.stored[a:a + 4 * count].view("<u4").astype(np.int64).sum()) for a in (0, 32))
            expected = letters(1, total & 0xFFFFFFFF, 1, *(int(n) & 0xFFFFFFFF for n in scores[0][:42:7]))
            self.assertEqual(self.both(board, [1], 1, 72), expected)

    def test_loader_fills_the_ram(self):
        """A program and an AI model come from the flash chip. The model goes to the RAM, at
        the border between two parts of 256 MB."""
        model, _, pictures = random_model(3, 14, ((3, 8, 1), (3, 20, 2)), 240)
        place = (1 << 28) - 1024
        fast = FastModel(half_size(model), 4, 4096, Ram(1024), place)
        self.assertTrue(fast.in_ram)
        text = SHOW + """
def main():
    while True:
        receive()
        for i in range(49):
            AI[INPUTS + i] = picture[i]
        start_ai()
        show(wait_for_ai())
        show(AI[SCORES + 5])
"""
        room = 1024 - 64
        words = translate(text, {"INPUTS": fast.places[0] // 4, "SCORES": fast.places[-1] // 4},
                          {"picture": pictures[0].view("<u4").tolist()}, room, loader_at=room)[0]
        flash = flash_contents({2: [(0, words[:room]), (COMMANDS, fast.program), *ram_pieces(place, fast.stored)]})
        far = 17 << 20                      # the program lies far away in a big flash chip
        start = int(np.frombuffer(flash[8:12], "<u4")[0])
        flash = flash[:8] + np.array([far], "<u4").tobytes() + flash[12:64] + bytes(far - 64) + flash[start:]
        board = T2Board("test_ram_loader", loader_memory(1024), [0], ram_mb=1024, commands=256, weight_bytes=4096,
                        memory_bytes=len(fast.machine.data), **SMALL)
        said, _, _ = board.talk([1, 1], 1, 16, flash=flash, choose=[2])
        score = int(fast.run(pictures[:1])[0][0][5]) & 0xFFFFFFFF
        self.assertEqual("".join(a for a, _ in said), "?" + 2 * letters(1, score))

    def test_reads_digits_with_weights_in_the_ram(self):
        model, *_ = random_model(3, 14, ((3, 16, 1), (3, 32, 1)))
        rng = np.random.default_rng(3)
        pictures = rng.integers(0, 128, (4, 196), dtype=np.int8)
        right = [str(n) for n in model.scores(fold(pictures, 14)).argmax(axis=1)]
        chip = T2Chip(model, "test_ram_digits", frames=1, ram_mb=2048, ram_at=2047 << 20, weight_bytes=4096,
                      commands=256, **SMALL)
        self.assertTrue(chip.model.in_ram)
        self.assertEqual([r["answer"] for r in chip.read(pictures)], right)


if __name__ == "__main__":
    unittest.main()
