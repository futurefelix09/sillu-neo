"""Checks the Verilog chip against the Python chip: same memory, same ticks."""
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from chip import Machine, assemble, compile_model
from hardware.verilog import BUILD, HERE, TOOLS, VerilogChip, run_tool

MULTIPLY_8X8 = Path(__file__).parent.parent / "programs" / "multiply_8x8.txt"


def random_program(rng, n, size):
    """A random program that uses every command the small chip knows."""
    def place(span):
        return int(rng.integers(0, (size - span) // n + 1)) * n

    lines, blocks_lost = ["SET r6, 3", "again:"], False

    def load_again():
        return [f"SET r1, {place(n * n)}", f"LOADA r1, {n}", f"LOADB r1, {n}"]
    for _ in range(12):
        r, step = rng.integers(1, 5), int(rng.integers(1, 4)) * n
        kind = rng.choice(["load", "load", "mul", "mul", "bias", "save", "save8", "swap", "add",
                           "one", "one"])
        if kind == "load":
            lines += [f"SET r{r}, {place(n * step)}", f"LOAD{rng.choice(['A', 'B'])} r{r}, {step}"]
        elif kind == "mul":
            lines += load_again() * blocks_lost + ["MUL"]
            blocks_lost = False
        elif kind == "one":
            depth = int(rng.integers(1, 5)) * n
            lines += [f"SET r2, {place(depth * n)}"]
            r = int(rng.choice([1, 3, 4]))
            lines += [f"SET r{r}, {place(depth)}", f"ONE r{r}, {depth}"]
            blocks_lost = True
        elif kind == "bias":
            lines += [f"SET r{r}, {place(4 * n)}", f"BIAS r{r}"]
        elif kind == "save":
            lines += [f"SET r{r}, {place(4 * n * n)}", f"SAVE r{r}, {4 * n}"]
        elif kind == "save8":
            lines += [f"SHIFT {rng.integers(0, 32)}", f"SET r{r}, {place(n * step)}",
                      f"SAVE8 r{r}, {step}"]
        elif kind == "swap":
            lines.append(f"SWAP r{rng.integers(0, 6)}")
        else:  # move backwards to a real address
            lines += [f"SET r{r}, {place(n * n) + 5 * n}", f"ADD r{r}, {-5 * n}",
                      f"LOADA r{r}, {n}"]
    lines += load_again() * blocks_lost
    return assemble("\n".join(lines + ["LOOP r6, again", "SET r0, 0", f"SAVE r0, {4 * n}",
                                       "STOP"]))


@unittest.skipUnless(TOOLS.exists(), "needs OSS CAD Suite")
class VerilogTests(unittest.TestCase):
    def compare(self, chip, program, data, position=0):
        machine = Machine(chip.n, bytes_per_tick=chip.n, memory_bytes=chip.memory_bytes)
        machine.write(0, data)
        report = machine.run(program, position=position)
        answer, ticks, error = chip.run(program, data, position)
        self.assertFalse(error)
        np.testing.assert_array_equal(answer, machine.data)
        self.assertEqual(ticks, report.total_ticks)

    def test_calculator_with_every_pair_of_numbers(self):
        BUILD.mkdir(exist_ok=True)
        run_tool("iverilog", "-g2005", "-Wall", "-Wno-timescale", "-o", BUILD / "calculator.vvp",
                 HERE / "test_calculator.v", HERE / "calculator.v")
        totals = np.array(run_tool("vvp", "-n", BUILD / "calculator.vvp").split()[:65536],
                          dtype=np.int64)
        numbers = np.arange(256).astype(np.uint8).view(np.int8).astype(np.int64)
        np.testing.assert_array_equal(totals, np.cumsum(np.outer(numbers, numbers)))

    def test_8x8_program(self):
        chip = VerilogChip(4, 512, 64)
        program = assemble(MULTIPLY_8X8.read_text())
        rng = np.random.default_rng(1)
        extremes = np.concatenate([np.full(128, 128), np.zeros(384)])  # 128 means -128
        self.compare(chip, program, extremes.astype(np.uint8))
        self.compare(chip, program, rng.integers(0, 256, 512, dtype=np.uint8))

    def test_random_programs(self):
        rng = np.random.default_rng(2)
        for n in (4, 8):
            chip = VerilogChip(n, 1024, 128)
            jobs = []
            for i in range(60):  # some memories are full of zeros, which ONE skips
                data = rng.integers(0, 256, 1024, dtype=np.uint8)
                data[rng.random(1024) < (0, 0.5, 0.9)[i % 3]] = 0
                jobs.append((random_program(rng, n, 1024), data))
            with ThreadPoolExecutor(3) as pool:
                list(pool.map(lambda job: self.compare(chip, *job), jobs))

    def test_loops_with_any_number(self):
        """The ticks show how often it went around: with 1, 0 or less it must not jump."""
        chip = VerilogChip(4, 512, 64)
        for a, b in ((5, 1), (1, 6), (0, 3), (-2, 2), (4, -3), (2, 0)):
            self.compare(chip, assemble(f"""
                SET r0, {a}
                SET r3, {b}
                SWAP r3
                one: LOOP r0, one
                two: LOOP r3, two
                SET r2, {a}
                three: LOOP r2, three
                SET r2, {b - 9}
                ADD r2, 9
                four: LOOP r2, four
                five: LOOP r5, five
                six: LOOP r7, six
                STOP""".replace(": ", ":\n")), np.zeros(512, dtype=np.uint8), position=b + 3)

    def test_rounding_at_the_edges(self):
        """SAVE8 around the numbers where the answer becomes 127, with every shift."""
        numbers, lines = [], []
        for shift in range(32):
            edge = (255 << shift) >> 1
            numbers += [min(v, 2**31 - 1) for v in (edge - 1, edge, edge + 1)] + [-1 - shift]
            lines += [f"SHIFT {shift}", f"SET r1, {shift * 16}", "BIAS r1",
                      f"SET r2, {512 + shift * 16}", "SAVE8 r2, 4"]
        data = np.concatenate([np.array(numbers, dtype="<i4").view(np.uint8), np.zeros(512, np.uint8)])
        self.compare(VerilogChip(4, 1024, 256), assemble("\n".join([*lines, "STOP"])), data)

    def test_small_ai_model(self):
        rng = np.random.default_rng(3)
        layers = [(rng.standard_normal((a, b)), rng.standard_normal(b))
                  for a, b in ((10, 12), (12, 6), (6, 5))]
        inputs = rng.integers(0, 128, (4, 10), dtype=np.int8)
        inputs[inputs < 40] = 0
        for one in (False, True):
            model = compile_model(layers, inputs, grid_size=4, one_at_a_time=one)
            size = (model.memory_bytes + 3) // 4 * 4
            model.machine.write(0, np.pad(inputs, ((0, 0), (0, 2)))[:model.batch])
            data = np.zeros(size, dtype=np.uint8)
            data[:model.memory_bytes] = model.machine.data
            self.compare(VerilogChip(4, size, 128), model.program, data)

    def test_mistakes_stop_the_chip(self):
        chip = VerilogChip(4, 512, 64)
        data = np.arange(512, dtype=np.uint8)
        for text in ("SET r1, 512\nLOADA r1, 4\nSTOP",   # past the end
                     "SET r1, -4\nLOADA r1, 4\nSTOP",    # before the start
                     "SET r1, 2\nSAVE r1, 16\nSTOP",     # not on a word
                     "SET r1, 504\nSAVE8 r1, 8\nSTOP",   # runs past the end
                     "SET r1, -4\nSAVE r1, 16\nSTOP",    # only the first word is before it
                     "SET r1, -4\nSAVE8 r1, 4\nSTOP",
                     "ONE r1, 0\nSTOP", "ONE r1, 6\nSTOP",  # not whole words
                     "SET r2, 500\nONE r1, 16\nSTOP",   # B runs past the end
                     "STREAM 16\nSTOP",                  # not in the small chip
                     "MUL"):                             # no STOP
            answer, _, error = chip.run(assemble(text), data)
            self.assertTrue(error, text)
            np.testing.assert_array_equal(answer[:504], data[:504], err_msg=text)


if __name__ == "__main__":
    unittest.main()
