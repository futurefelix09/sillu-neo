import unittest
from pathlib import Path

import numpy as np

from chip import Machine, assemble, decode
from chip.program import COMMANDS, encode

MULTIPLY_8X8 = Path(__file__).parent.parent / "programs" / "multiply_8x8.txt"
MULTIPLY_4X4 = """
SET r1, 0
SET r2, 16
SET r3, 32
LOADA r1, 4
LOADB r2, 4
MUL
SAVE r3, 16
STOP
"""


class ProgramTests(unittest.TestCase):
    def test_encode_and_decode(self):
        self.assertEqual(encode("ADD", 2, -1), 0x22FFFFFF)  # by hand
        for name in COMMANDS:
            for value in (-(2**23), -1, 0, 1, 2**23 - 1):
                self.assertEqual(decode(encode(name, 7, value)), (name, 7, value))

    def test_mistakes_name_the_line(self):
        for bad in ("JUMP r1, 2", "SET r8, 1", "SET 1, 1", "SET r1",
                    "SET r1, 8388608", "LOOP r1, nowhere", "MUL r1"):
            with self.assertRaisesRegex(ValueError, "line 2", msg=bad):
                assemble("SET r1, 1\n" + bad)


class MachineTests(unittest.TestCase):
    def test_hand_calculated_4x4(self):
        machine = Machine()
        machine.write(0, np.ones((2, 4, 4), dtype=np.int8))
        r = machine.run(assemble(MULTIPLY_4X4))
        np.testing.assert_array_equal(machine.read(32, (4, 4)), np.full((4, 4), 4))
        self.assertEqual(r.command_ticks, 8)
        self.assertEqual(r.waiting_ticks, 6)  # 16/16 + 16/16 + 64/16
        self.assertEqual(r.calc_ticks, 10)
        self.assertEqual(r.total_ticks, 24)

    def test_8x8_program_matches_numpy(self):
        program = assemble(MULTIPLY_8X8.read_text())
        rng = np.random.default_rng(3)
        cases = [rng.integers(-128, 128, (2, 8, 8), dtype=np.int8)
                 for _ in range(100)]
        cases.append(np.full((2, 8, 8), -128, dtype=np.int8))
        for a, b in cases:
            machine = Machine()
            machine.write(0, a)
            machine.write(64, b)
            r = machine.run(program)
            np.testing.assert_array_equal(
                machine.read(128, (8, 8)), a.astype(np.int64) @ b.astype(np.int64))
            np.testing.assert_array_equal(machine.read(0, (8, 8), np.int8), a)
            np.testing.assert_array_equal(machine.read(64, (8, 8), np.int8), b)
            self.assertFalse(machine.data[384:].any())  # nothing written past the end
            self.assertEqual(r.multiplications, 8 * 8 * 8)

    def test_loop_count(self):
        r = Machine().run(assemble("SET r1, 5\nagain:\nADD r2, 1\nLOOP r1, again\nSTOP"))
        self.assertEqual(r.command_ticks, 1 + 5 * 2 + 1)

    def test_bad_programs_are_stopped(self):
        with self.assertRaisesRegex(ValueError, "without STOP"):
            Machine().run(assemble("MUL"))
        with self.assertRaisesRegex(RuntimeError, "did not stop"):
            Machine().run(assemble("again:\nSET r1, 2\nLOOP r1, again\nSTOP"), 100)
        for address in (-1, 4090):
            with self.assertRaisesRegex(ValueError, "outside the memory"):
                Machine().run(assemble(f"SET r1, {address}\nLOADA r1, 4\nSTOP"))


if __name__ == "__main__":
    unittest.main()
