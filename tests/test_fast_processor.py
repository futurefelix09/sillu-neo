"""Checks Sillu Neo's fast processor against PicoRV32, using random programs."""
import re
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from hardware.riscv import assemble_riscv
from hardware.verilog import BUILD, HERE, PROJECT, TOOLS, run_tool

from .test_processor import (DATA, EBREAK, RESULTS, WORDS, branch, i_type, jal, r_type, store, upper)

LOAD, NUMBER, JALR = 0x03, 0x13, 0x67


def random_program(rng):
    """Every RV32I instruction except FENCE and ECALL, and MUL, inside a loop.

    r1 to r27 are random, but most instructions only use a few of them. So they often need
    the result of the instruction just before. r28 holds the first digit of outside addresses,
    r29 is a jump address, r30 counts, and r31 is the data address. It changes between the
    processor's own memory and outside.
    """
    few = rng.integers(0, 28, 4)

    def reg():
        return int(rng.choice(few) if rng.random() < 0.7 else rng.integers(0, 28))

    code = [upper(1, 31, 0x37), i_type(DATA + 512 - 4096, 31, 0, 31), upper(0x50000, 28, 0x37)]
    for r in range(1, 28):
        special = rng.choice([0, 1, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF])
        value = int(special if rng.random() < 0.3 else rng.integers(0, 2**32))
        low = (value & 0xFFF ^ 0x800) - 0x800
        code += [upper(value - low >> 12, r, 0x37), i_type(low, r, 0, r)]
    code.append(i_type(3, 0, 0, 30))
    top = len(code)
    jumps, second_halves = [], set()  # (place, counted from, target, how to write it)

    def jump(start, target, write):
        jumps.append((len(code), start, target, write))
        code.append(None)

    kinds = ["reg", "number", "load", "store", "branch", "jal", "jalr", "upper", "change", "mul"]
    for _ in range(200):
        kind = rng.choice(kinds, p=[.17, .17, .16, .14, .13, .03, .03, .05, .06, .06])
        if kind == "reg":
            f3 = int(rng.integers(0, 8))
            code.append(r_type(0x20 if f3 in (0, 5) and rng.random() < 0.5 else 0, reg(), reg(), f3, reg()))
        elif kind == "mul":
            code.append(r_type(1, reg(), reg(), 0, reg()))
        elif kind == "number":
            f3, number = int(rng.integers(0, 8)), int(rng.integers(-2048, 2048))
            if f3 in (1, 5):
                number = (number & 31) | (0x400 if f3 == 5 and rng.random() < 0.5 else 0)
            code.append(i_type(number, reg(), f3, reg()))
        elif kind in ("load", "store"):
            f3 = int(rng.choice([0, 1, 2, 4, 5] if kind == "load" else [0, 1, 2]))
            size = 1 << (f3 & 3)        # often the same few places, to load what was just stored
            number = int(rng.integers(-512 // size, 512 // size) if rng.random() < .4 else rng.integers(0, 8 // size)) * size
            code.append(i_type(number, 31, f3, reg(), LOAD) if kind == "load" else store(number, reg(), 31, f3))
        elif kind == "change":
            code.append(r_type(0, 28, 31, 4, 31))
        elif kind == "branch":  # skip up to 3 of the instructions after it
            jump(len(code), len(code) + int(rng.integers(1, 5)),
                 partial(branch, rs2=reg(), rs1=reg(), f3=int(rng.choice([0, 1, 4, 5, 6, 7]))))
        elif kind == "jal":
            jump(len(code), len(code) + int(rng.integers(1, 5)), partial(jal, rd=reg()))
        elif kind == "jalr":  # the lowest bit of the address must be ignored
            code.append(upper(0, 29, 0x17))
            second_halves.add(len(code))
            to, odd = reg(), int(rng.integers(0, 2))
            jump(len(code) - 1, len(code) - 1 + int(rng.integers(2, 5)),
                 lambda offset, to=to, odd=odd: i_type(offset + odd, 29, 0, to, JALR))
        else:
            code.append(upper(int(rng.integers(0, 2**20)), reg(), int(rng.choice([0x37, 0x17]))))
    code += [i_type(0, 0, 0, 0)] * 5  # a place to land for the last jumps
    for place, start, target, write in jumps:
        while target in second_halves:  # landing there could loop forever
            target += 1
        code[place] = write(4 * (target - start))
    code += [i_type(-1, 30, 0, 30), 0]
    code[-1] = branch(4 * (top - len(code) + 1), 0, 30, 1)
    code += [upper(1, 29, 0x37)]
    code += [store(RESULTS - 4096 + 4 * r, r, 29, 2) for r in range(32)]
    code.append(EBREAK)
    memory = rng.integers(0, 2**32, WORDS, dtype=np.uint64)
    memory[:DATA // 4] = EBREAK
    memory[:len(code)] = code
    return memory


def run(programs, ours, processor=HERE / "fast_processor.v"):
    """Returns (memory after each program, whether each one stopped, ticks)."""
    BUILD.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=BUILD) as folder:
        folder = Path(folder)
        (folder / "programs.hex").write_text("\n".join(f"{int(w):08x}" for program in programs for w in program))
        run_tool("iverilog", "-g2005", "-s", "test_fast_processor", f"-Ptest_fast_processor.OURS={ours}",
                 f"-Ptest_fast_processor.PROGRAMS={len(programs)}", "-o", folder / "test.vvp",
                 HERE / "test_fast_processor.v", processor, HERE / "others" / "picorv32.v")
        short = folder.relative_to(PROJECT).as_posix()
        output = run_tool("vvp", "-n", folder / "test.vvp", f"+programs={short}/programs.hex",
                          f"+answer={short}/answer.hex")
        if "PROBLEM" in output:
            raise RuntimeError(output[:300])
        text = (folder / "answer.hex").read_text().split()
    found = re.findall(r"PROGRAM \d+ stuck=(.) ticks=(\d+)", output)
    return (np.array(text).reshape(len(programs), WORDS), [s == "1" for s, _ in found],
            [int(t) for _, t in found])


def program(*code):
    memory = np.full(WORDS, EBREAK, dtype=np.uint64)
    memory[:len(code)] = code
    return memory


@unittest.skipUnless(TOOLS.exists(), "needs OSS CAD Suite")
class FastProcessorTests(unittest.TestCase):
    def compare(self, programs, processor=HERE / "fast_processor.v"):
        with ThreadPoolExecutor(2) as pool:
            ours, pico = pool.submit(run, programs, 1, processor), pool.submit(run, programs, 0)
            ours, pico = ours.result(), pico.result()
        self.assertTrue(all(pico[1]) and all(ours[1]), "a program did not stop")
        np.testing.assert_array_equal(ours[0], pico[0])
        return ours[0]

    def test_random_programs_match_picorv32(self):
        rng = np.random.default_rng(1)
        answers = self.compare([random_program(rng) for _ in range(300)])
        # The programs really ran to the end, and saved register 0 as 0.
        self.assertTrue((answers[:, RESULTS // 4] == "00000000").all())
        ends = {a[1:] for a in answers[:, RESULTS // 4 + 31]}
        self.assertEqual(ends, {f"{DATA + 512:07x}"})

    def test_circuits_match_picorv32(self):
        """The same check after turning the processor into basic logic gates."""
        circuits = BUILD / "fast_processor_gates.v"
        BUILD.mkdir(exist_ok=True)
        run_tool("yosys", "-q", "-p", "read_verilog hardware/fast_processor.v; "
                 "synth -top fast_processor -flatten; write_verilog -noattr "
                 + circuits.relative_to(PROJECT).as_posix())
        rng = np.random.default_rng(2)
        self.compare([random_program(rng) for _ in range(10)], circuits)

    def test_multiplying_numbers_at_the_edges(self):
        numbers = [0, 1, 2, 0xFFFF, 0x10000, 0x10001, 0x7FFFFFFF, 0x80000000, 0xFFFF0000, 0xFFFFFFFF, 0x12345678]
        code = [upper(1, 29, 0x37)]
        for r, n in enumerate(numbers, 1):
            low = (n & 0xFFF ^ 0x800) - 0x800
            code += [upper(n - low >> 12, r, 0x37), i_type(low, r, 0, r)]
        for i in range(121):
            code += [r_type(1, 1 + i // 11, 1 + i % 11, 0, 20), store(RESULTS - 4096 + 4 * i, 20, 29, 2)]
        answers = run([program(*code)], 1)[0][0]
        expected = [f"{numbers[i // 11] * numbers[i % 11] & 0xFFFFFFFF:08x}" for i in range(121)]
        self.assertEqual(answers[RESULTS // 4:][:121].tolist(), expected)

    def test_bad_instructions_stop_it(self):
        """Nothing after them may happen, but everything before them must."""
        two = i_type(2, 0, 0, 1)            # r1 = 2
        cases = [[0x00000000], [0xFFFFFFFF], [0x00000073], [EBREAK],
                 [two, i_type(0, 1, 2, 2, LOAD)],    # word at address 2
                 [two, i_type(1, 1, 1, 2, LOAD)],    # half at address 3
                 [two, store(1024, 1, 1, 2)], [two, store(1025, 1, 1, 1)],
                 [upper(0x50000, 1, 0x37), store(1026, 1, 1, 2)],     # outside, badly placed
                 [two, i_type(0, 1, 0, 0, JALR)],    # jump to address 2
                 [r_type(1, 1, 1, 1, 1)], [r_type(1, 1, 1, 4, 1)],   # MULH and DIV
                 [r_type(0x20, 1, 1, 1, 1)], [i_type(0, 0, 3, 1, LOAD)],
                 [i_type(0xC00, 0, 2, 1, 0x73)]]     # read the cycle counter
        for base in (0, 0x50000):
            before = [upper(base, 3, 0x37), i_type(7, 0, 0, 4), store(1032, 4, 3, 2)]
            programs = [program(*before, *case, store(1024, 0, 0, 2), store(1028, 0, 0, 2)) for case in cases]
            answers, stopped, _ = run(programs, 1)
            self.assertTrue(all(stopped))
            for case, words, after in zip(cases, programs, answers):
                words[1032 // 4] = 7
                self.assertEqual([f"{int(w):08x}" for w in words], after.tolist(), case)

    def test_a_jump_hides_bad_instructions(self):
        """The one after a jump is fetched, but must not do anything."""
        for hidden in (0, 0xFFFFFFFF, store(1024, 0, 0, 2), i_type(2, 0, 2, 2, LOAD)):
            words = program(jal(8, 1), hidden, i_type(8, 0, 0, 2), store(1028, 1, 0, 2))
            answers, stopped, _ = run([words], 1)
            self.assertTrue(stopped[0])
            self.assertEqual(answers[0][256:258].tolist(), [f"{EBREAK:08x}", "00000004"])

    def test_ticks(self):
        """One tick for each instruction, except where fast_processor.v says otherwise."""
        def ticks(text):
            words = assemble_riscv(text)
            return run([program(*words)], 1)[2][0]
        nothing = ticks("addi t0, zero, 1")
        for ticks_more, text in ((10, "addi t0, t0, 1\n" * 10), (10, "sw t0, 1024(zero)\n" * 10),
                                 (2, "lw t1, 1024(zero)\naddi t2, t0, 1"), (3, "lw t1, 1024(zero)\naddi t2, t1, 1"),
                                 (3, "lw t1, 1024(zero)\nadd t2, t0, t1"),
                                 # The number 6 stands where another instruction would say t1.
                                 (2, "lw t1, 1024(zero)\naddi t2, t0, 6"), (3, "lw t1, 1024(zero)\nli t2, 0x30000"),
                                 (3, "lw t1, 1024(zero)\nsw t1, 1028(zero)"),
                                 (2, "mul t1, t0, t0\naddi t2, t0, 1"), (3, "mul t1, t0, t0\naddi t2, t1, 1"),
                                 (3, "beq t0, t0, a\na:\naddi t1, t0, 1"), (2, "bne t0, t0, a\na:\naddi t1, t0, 1"),
                                 (2, "j a\na:")):
            self.assertEqual(ticks("addi t0, zero, 1\n" + text) - nothing, ticks_more, text)

    def test_fence_does_nothing(self):
        answers, stopped, _ = run([program(i_type(7, 0, 0, 1), 0x0FF0000F, store(1024, 1, 0, 2))], 1)
        self.assertTrue(stopped[0])
        self.assertEqual(answers[0][256], "00000007")


if __name__ == "__main__":
    unittest.main()
