"""Checks the tool that trains the chip on your own data."""
import contextlib
import csv
import io
import re
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

import sillu
from chip import compile_model
from hardware.verilog import PROJECT, TOOLS, run_tool


class SilluTests(unittest.TestCase):
    def setUp(self):
        (PROJECT / ".tmp").mkdir(exist_ok=True)
        self.folder = Path(tempfile.mkdtemp(dir=PROJECT / ".tmp"))
        self.addCleanup(shutil.rmtree, self.folder, ignore_errors=True)
        patch = mock.patch.object(sillu, "CHIPS", self.folder / "chips")
        patch.start()
        self.addCleanup(patch.stop)
        self.rng = np.random.default_rng(0)

    def quiet(self, job, *args, **options):
        """Returns (result, printed text)."""
        with contextlib.redirect_stdout(io.StringIO()) as text:
            result = job(*args, **options)
        return result, text.getvalue()

    def table(self, name, answers, rows=30, spread=0.05):
        """Each answer has its own spot. The numbers are far from 0..127 on purpose."""
        spots = np.random.default_rng(1).uniform(-1, 1, (len(answers), 6))
        path = self.folder / name
        with open(path, "w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow([f"sensor {i}" for i in range(6)] + ["answer"])
            for spot, answer in zip(spots, answers):
                for row in 5000 * (spot + self.rng.normal(0, spread, (rows, 6))):
                    writer.writerow([*row.round(2), answer])
        return path

    def test_table_with_more_than_ten_answers(self):
        answers = [f"thing {i:02}" for i in range(14)]
        result, _ = self.quiet(sillu.train_chip, self.table("many.csv", answers), "many")
        self.assertGreater(result["right"], 0.95)
        chip = sillu.TrainedChip("many")
        self.assertEqual(chip.names, answers)
        _, text = self.quiet(sillu.ask, "many", [self.table("new.csv", answers, rows=2)])
        self.assertEqual(len(text.splitlines()), 28)
        self.assertGreater(sum(f": thing {i // 2:02}" in line
                               for i, line in enumerate(text.splitlines())), 22)
        if not TOOLS.exists():
            return
        # The Verilog chip must agree, also for the answers "a" to "d".
        new = self.table("new.csv", answers[:], rows=1)
        labels, inputs = chip.read([new])
        soc = sillu.SocChip(chip.model, "test_user", unsure=0)
        said = "".join(a for a, _ in soc.read(inputs))
        self.assertEqual(said, "".join(sillu.ANSWERS[g] for g in chip.answer(inputs)[0]))
        self.assertTrue(set("abcd") & set(said))

        # The exported folder must work by itself, without the rest of the project.
        same, _ = self.quiet(sillu.build, "many", [new])
        self.assertTrue(same)
        folder = self.folder / "chips" / "many" / "verilog"
        self.assertNotIn("hardware/build", (folder / "board.v").read_text())
        (folder / "pictures.hex").write_text("\n".join(f"{v:02x}" for v in inputs[:3].ravel().tolist()))
        run_tool("iverilog", "-g2005", "-s", "test_soc", "-Ptest_soc.PICTURES=3",
                 f"-Ptest_soc.PIXELS={inputs.shape[1]}", "-o", "try.vvp",
                 *sorted(p.name for p in folder.glob("*.v")), cwd=folder)
        output = run_tool("vvp", "-n", "try.vvp", "+pictures=pictures.hex", cwd=folder)
        guesses, sure = chip.answer(inputs[:3])
        self.assertEqual(re.findall("ANSWER (.)", output),
                         [sillu.ANSWERS[g] if s else "?" for g, s in zip(guesses, sure)])

    def test_colour_pictures_and_separate_test(self):
        for kind, count in (("learn", 20), ("later", 10)):
            for name, ink in (("green", (40, 160, 40)), ("red", (190, 40, 40))):
                folder = self.folder / kind / name
                folder.mkdir(parents=True)
                for i in range(count):
                    x = np.full((30, 40, 3), 230) + self.rng.integers(-15, 16, (30, 40, 3))
                    x[8:22, 10:30] = np.array(ink) + self.rng.integers(-30, 31, 3)
                    Image.fromarray(np.clip(x, 0, 255).astype(np.uint8)).save(folder / f"{i}.png")
        result, _ = self.quiet(sillu.train_chip, self.folder / "learn", "fruit",
                               self.folder / "later", side=8, colour=True)
        self.assertEqual((result["tested"], result["right"]), (20, 1))
        _, text = self.quiet(sillu.ask, "fruit", [self.folder / "later" / "red" / "0.png"])
        self.assertRegex(text, r"^0\.png: .*red")

    def test_copies_do_not_reach_the_test(self):
        path = self.table("few.csv", ["yes", "no"], rows=12)
        lines = path.read_text().splitlines()
        path.write_text("\n".join(lines + lines[1:]))
        _, text = self.quiet(sillu.train_chip, path, "few")
        self.assertIn("24 examples, 2 answers (24 exact copies left out)", text)
        parts = sillu.split(np.repeat([0, 1, 2], [10, 40, 100]), self.rng)
        self.assertEqual(sorted(np.concatenate(parts)), list(range(150)))
        self.assertEqual([len(p) for p in parts], [104, 23, 23])

    def test_mistakes_are_explained(self):
        good = "a,b,answer\n" + "".join(f"{i},{i * 2},{'x' if i % 2 else 'y'}\n" for i in range(40))
        for text, message in (("a,b,answer\n1,2\n", "row 2: has 2 cells"),
                              ("a,b,answer\n1,hot,x\n", 'row 2, column "b": "hot" is not a number'),
                              ("a,b,answer\n1,,x\n", "is not a number"),
                              ("a,b,answer\n1,2,x\n3,4,x\n", "2 to 36 answers"),
                              ("a,b,answer\n1,2,x\n3,4,y\n", "Each answer needs 10")):
            path = self.folder / "bad.csv"
            path.write_text(text)
            with self.assertRaisesRegex(sillu.Problem, message):
                self.quiet(sillu.train_chip, path, "bad")
        with self.assertRaisesRegex(sillu.Problem, "no trained chip"):
            sillu.ask("nothing", ["x.csv"])
        with self.assertRaisesRegex(sillu.Problem, "cannot read the picture"):
            (self.folder / "fake.png").write_text("not a picture")
            sillu.read_picture(self.folder / "fake.png", 20, False)
        (self.folder / "good.csv").write_text(good)
        (self.folder / "other.csv").write_text(good.replace("a,b,answer", "a,c,answer"))
        with self.assertRaisesRegex(sillu.Problem, "same columns"):
            self.quiet(sillu.train_chip, self.folder / "good.csv", "bad", self.folder / "other.csv")

    def test_saved_shifts_give_the_same_chip(self):
        layers = [(self.rng.standard_normal((16, 12)), self.rng.standard_normal(12)),
                  (self.rng.standard_normal((12, 5)), self.rng.standard_normal(5))]
        x = self.rng.integers(0, 128, (50, 16), dtype=np.int8)
        first = compile_model(layers, x, grid_size=4, one_at_a_time=True)
        again = compile_model(layers, None, grid_size=4, one_at_a_time=True, shifts=first.shifts)
        self.assertGreater(first.shifts[0], 0)
        self.assertTrue(np.array_equal(first.run(x)[0], again.run(x)[0]))
        self.assertEqual(first.output_scale, again.output_scale)


if __name__ == "__main__":
    unittest.main()
