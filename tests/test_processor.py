"""Checks our processor against PicoRV32, using random programs."""
import re
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from hardware.verilog import BUILD, HERE, PROJECT, TOOLS, run_tool

WORDS = 1024
DATA = 2048          # programs use bytes 2048 to 3071 for data
RESULTS = 3072       # and save every register here at the end
EBREAK = 0x00100073  # stops the processor


def r_type(f7, rs2, rs1, f3, rd, kind=0x33):
    return f7 << 25 | rs2 << 20 | rs1 << 15 | f3 << 12 | rd << 7 | kind


def i_type(number, rs1, f3, rd, kind=0x13):
    return (number & 0xFFF) << 20 | rs1 << 15 | f3 << 12 | rd << 7 | kind


def store(number, rs2, rs1, f3):
    return r_type((number >> 5) & 127, rs2, rs1, f3, number & 31, 0x23)


def branch(offset, rs2, rs1, f3):
    return ((offset >> 12 & 1) << 31 | (offset >> 5 & 63) << 25 | rs2 << 20 | rs1 << 15
            | f3 << 12 | (offset >> 1 & 15) << 8 | (offset >> 11 & 1) << 7 | 0x63)


def jal(offset, rd):
    return ((offset >> 20 & 1) << 31 | (offset >> 1 & 1023) << 21 | (offset >> 11 & 1) << 20
            | (offset >> 12 & 255) << 12 | rd << 7 | 0x6F)


def upper(number, rd, kind):
    return (number & 0xFFFFF) << 12 | rd << 7 | kind


def random_program(rng):
    """Every RV32I instruction except FENCE and ECALL, inside a loop.

    r1 to r28 are random, r29 is a jump address, r30 counts and r31 is the data
    address.
    """
    def reg():
        return int(rng.integers(0, 29))

    code = [upper(1, 31, 0x37), i_type(DATA + 512 - 4096, 31, 0, 31)]
    for r in range(1, 29):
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

    for _ in range(170):
        kind, f3 = rng.choice(["reg", "number", "load", "store", "branch", "jal", "jalr",
                               "upper"], p=[.25, .25, .12, .12, .12, .04, .04, .06]), 0
        if kind == "reg":
            f3 = int(rng.integers(0, 8))
            f7 = 0x20 if f3 in (0, 5) and rng.random() < 0.5 else 0
            code.append(r_type(f7, reg(), reg(), f3, reg()))
        elif kind == "number":
            f3 = int(rng.integers(0, 8))
            number = int(rng.integers(-2048, 2048))
            if f3 in (1, 5):
                number = (number & 31) | (0x400 if f3 == 5 and rng.random() < 0.5 else 0)
            code.append(i_type(number, reg(), f3, reg()))
        elif kind in ("load", "store"):
            f3 = int(rng.choice([0, 1, 2, 4, 5] if kind == "load" else [0, 1, 2]))
            size = 1 << (f3 & 3)
            number = int(rng.integers(-512 // size, 512 // size)) * size
            code.append(i_type(number, 31, f3, reg(), 0x03) if kind == "load"
                        else store(number, reg(), 31, f3))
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
                 lambda offset, to=to, odd=odd: i_type(offset + odd, 29, 0, to, 0x67))
        else:
            code.append(upper(int(rng.integers(0, 2**20)), reg(), int(rng.choice([0x37, 0x17]))))
    code += [i_type(0, 0, 0, 0)] * 5  # a place to land for the last jumps
    for place, start, target, write in jumps:
        while target in second_halves:  # landing there could loop forever
            target += 1
        code[place] = write(4 * (target - start))
    code += [i_type(-1, 30, 0, 30)]
    code += [branch(4 * (top - len(code)), 0, 30, 1)]
    code += [upper(1, 29, 0x37)]
    code += [store(RESULTS - 4096 + 4 * r, r, 29, 2) for r in range(32)]
    code.append(EBREAK)
    memory = rng.integers(0, 2**32, WORDS, dtype=np.uint64)
    memory[:DATA // 4] = EBREAK
    memory[:len(code)] = code
    return memory


def run(programs, ours, processor=HERE / "processor.v"):
    """Returns (memory after each program, whether each one stopped, ticks)."""
    BUILD.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=BUILD) as folder:
        folder = Path(folder)
        (folder / "programs.hex").write_text(
            "\n".join(f"{int(w):08x}" for program in programs for w in program))
        run_tool("iverilog", "-g2005", "-s", "test_processor", f"-Ptest_processor.OURS={ours}",
                 f"-Ptest_processor.PROGRAMS={len(programs)}", "-o", folder / "test.vvp",
                 HERE / "test_processor.v", processor, HERE / "others" / "picorv32.v")
        short = folder.relative_to(PROJECT).as_posix()
        output = run_tool("vvp", "-n", folder / "test.vvp", f"+programs={short}/programs.hex",
                          f"+answer={short}/answer.hex")
        text = (folder / "answer.hex").read_text().split()
    found = re.findall(r"PROGRAM \d+ stuck=(.) ticks=(\d+)", output)
    return (np.array(text).reshape(len(programs), WORDS), [s == "1" for s, _ in found],
            [int(t) for _, t in found])


def compare(programs, processor=HERE / "processor.v"):
    with ThreadPoolExecutor(2) as pool:
        ours = pool.submit(run, programs, 1, processor)
        pico = pool.submit(run, programs, 0)
        ours, pico = ours.result(), pico.result()
    assert all(pico[1]) and all(ours[1]), "a program did not stop"
    np.testing.assert_array_equal(ours[0], pico[0])
    return ours, pico


@unittest.skipUnless(TOOLS.exists(), "needs OSS CAD Suite")
class ProcessorTests(unittest.TestCase):
    def test_random_programs_match_picorv32(self):
        rng = np.random.default_rng(1)
        programs = [random_program(rng) for _ in range(200)]
        (answers, _, _), _ = compare(programs)
        # The programs really ran to the end, and saved register 0 as 0.
        self.assertTrue((answers[:, RESULTS // 4] == "00000000").all())
        self.assertTrue((answers[:, RESULTS // 4 + 31] == f"{DATA + 512:08x}").all())

    def test_circuits_match_picorv32(self):
        # The same check after turning the processor into basic logic gates.
        circuits = BUILD / "processor_gates.v"
        BUILD.mkdir(exist_ok=True)
        run_tool("yosys", "-q", "-p", "read_verilog hardware/processor.v; "
                 "synth -top processor -flatten; write_verilog -noattr "
                 + circuits.relative_to(PROJECT).as_posix())
        rng = np.random.default_rng(2)
        compare([random_program(rng) for _ in range(10)], circuits)

    def test_bad_instructions_stop_it(self):
        def program(*code):
            memory = np.full(WORDS, EBREAK, dtype=np.uint64)
            save = [store(1024, 0, 0, 2)]  # must not be reached
            memory[:len(code) + 1] = list(code) + save
            return memory

        two = i_type(2, 0, 0, 1)  # r1 = 2
        cases = [[0x00000000], [0xFFFFFFFF], [0x00000073], [EBREAK],
                 [two, i_type(0, 1, 2, 2, 0x03)],    # word at address 2
                 [two, i_type(1, 1, 1, 2, 0x03)],    # half at address 3
                 [two, store(1024, 1, 1, 2)], [two, store(1025, 1, 1, 1)],
                 [two, i_type(0, 1, 0, 0, 0x67)],    # jump to address 2
                 [r_type(1, 1, 1, 0, 1)],            # multiply: not in RV32I
                 [r_type(0x20, 1, 1, 1, 1)], [i_type(0, 0, 3, 1, 0x03)],
                 [i_type(0xC00, 0, 2, 1, 0x73)]]     # read the cycle counter
        programs = [program(*case) for case in cases]
        answers, stopped, _ = run(programs, 1)
        self.assertTrue(all(stopped))
        for case, before, after in zip(cases, programs, answers):
            self.assertEqual([f"{int(w):08x}" for w in before], after.tolist(), case)

    def test_fence_does_nothing(self):
        memory = np.full(WORDS, EBREAK, dtype=np.uint64)
        memory[:3] = [i_type(7, 0, 0, 1), 0x0FF0000F, store(1024, 1, 0, 2)]
        answers, stopped, _ = run([memory], 1)
        self.assertTrue(stopped[0])
        self.assertEqual(answers[0][256], "00000007")


if __name__ == "__main__":
    unittest.main()
