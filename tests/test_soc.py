"""Checks the system on a chip: does it give Python's answers by itself?"""
import unittest
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from chip import assemble, compile_model
from hardware.riscv import assemble_riscv
from hardware.soc import SocChip
from hardware.verilog import TOOLS
from meter.number import best_digit, read_numbers


def small_model(seed):
    rng = np.random.default_rng(seed)
    layers = [(rng.standard_normal((16, 12)), rng.standard_normal(12)),
              (rng.standard_normal((12, 10)), None)]
    pictures = rng.integers(0, 128, (12, 16), dtype=np.int8)
    return compile_model(layers, pictures, grid_size=4, one_at_a_time=True), pictures


class RiscvTests(unittest.TestCase):
    def test_known_instructions(self):
        # Checked by hand against the RISC-V manual's layouts.
        for text, word in (("addi a0, a0, 1", 0x00150513), ("add a0, a1, a2", 0x00C58533),
                           ("lw a0, 4(sp)", 0x00412503), ("sw a0, 4(sp)", 0x00A12223),
                           ("jalr zero, 0(ra)", 0x00008067),
                           ("sub a0, a1, a2", 0x40C58533), ("srai a0, a0, 3", 0x40355513),
                           ("lbu a0, 1(a1)", 0x0015C503), ("sb a0, 1(a1)", 0x00A580A3), ("andi t1, t1, -1", 0xFFF37313)):
            self.assertEqual(assemble_riscv(text), [word], text)
        self.assertEqual(assemble_riscv("here:\nj here\nbeq zero, zero, here"),
                         [0x0000006F, 0xFE000EE3])
        self.assertEqual(assemble_riscv("li a0, 0x12345FFF"), [0x12346537, 0xFFF50513])

    def test_mistakes_name_the_line(self):
        for bad in ("dance a0", "addi a0, a0, 5000", "lw a0, 0(q9)", "j nowhere"):
            with self.assertRaisesRegex(ValueError, "line 2"):
                assemble_riscv("li a0, 1\n" + bad)


@unittest.skipUnless(TOOLS.exists(), "needs OSS CAD Suite")
class SocTests(unittest.TestCase):
    def test_answers_match_python(self):
        def check(job):
            seed, ours = job
            model, pictures = small_model(seed)
            correct = model.run(pictures)[0].argmax(axis=1)
            answers = SocChip(model, f"test_soc_{seed}_{ours}", our_processor=ours).read(pictures)
            return "".join(a for a, _ in answers), "".join(map(str, correct))

        with ThreadPoolExecutor(3) as pool:
            results = list(pool.map(check, [(0, True), (1, True), (2, True), (0, False)]))
        for got, correct in results:
            self.assertEqual(got, correct)
        self.assertGreater(len(set("".join(c for _, c in results))), 4)  # varied answers

    def test_engine_error_is_reported(self):
        model, pictures = small_model(0)
        soc = SocChip(model, "test_soc_error", engine_program=assemble("SET r1, -4\nLOADA r1, 4"))
        self.assertEqual([a for a, _ in soc.read(pictures[:1])], ["E"])

    def test_missing_pixels_are_never_guessed(self):
        model, pictures = small_model(0)
        with self.assertRaisesRegex(RuntimeError, "PROBLEM stuck=0"):  # keeps waiting
            SocChip(model, "test_soc_missing").read(pictures[:1, :-1])

    def test_keeps_up_with_a_very_fast_sender(self):
        model, pictures = small_model(0)
        fast = SocChip(model, "test_soc_fast", ticks_per_bit=4).read(pictures)
        normal = SocChip(model, "test_soc_normal").read(pictures)
        self.assertEqual([a for a, _ in fast], [a for a, _ in normal])

    def test_says_when_it_is_unsure(self):
        model, pictures = small_model(1)
        scores = model.run(pictures)[0]
        order = np.sort(scores, axis=1)
        margin = order[:, -1] - order[:, -2]
        unsure = int(np.median(margin))
        correct = ["?" if m < unsure else str(s.argmax()) for m, s in zip(margin, scores)]
        answers = SocChip(model, "test_soc_unsure", unsure=unsure).read(pictures)
        self.assertEqual([a for a, _ in answers], correct)
        self.assertIn("?", correct)

    def test_whole_numbers_match_python(self):
        def check(job):
            seed, wheels, ours = job
            model, _ = small_model(seed)
            rng = np.random.default_rng(seed)
            meters = rng.integers(0, 128, (24, wheels, 16), dtype=np.int8)
            scores = model.run(meters.reshape(-1, 16))[0].reshape(24, wheels, 10).astype(np.int64)
            # Limits that make every turn from 0 to 4 quarters happen.
            last, row = scores[:, -1], np.arange(24)
            first, _ = best_digit(last, np.full(24, 2))
            lead = last[row, first] - last[row, (first + 1) % 10]
            limits = [int(x) for x in np.percentile(lead, (80, 60, 40, 20))]
            unsure = int(np.median(best_digit(scores[:, 0], np.zeros(24, int))[1]) / 3)
            digits, sure = read_numbers(scores, limits, unsure)
            correct = ["".join(str(d) if s else "?" for d, s in zip(*r)) for r in zip(digits, sure)]
            soc = SocChip(model, f"test_soc_number_{seed}_{ours}", our_processor=ours,
                          unsure=unsure, wheels=wheels, limits=limits)
            return [text for text, _ in soc.read_numbers(meters)], correct

        with ThreadPoolExecutor(3) as pool:
            results = list(pool.map(check, [(3, 3, True), (4, 5, True), (5, 1, True), (4, 5, False)]))
        for got, correct in results:
            self.assertEqual(got, correct)
        everything = "".join("".join(c) for _, c in results)
        self.assertIn("?", everything)
        self.assertIn("9", everything)

    def test_whole_numbers_need_limits(self):
        model, _ = small_model(0)
        with self.assertRaisesRegex(ValueError, "need limits"):
            SocChip(model, "test_soc_limits", wheels=5)


if __name__ == "__main__":
    unittest.main()
