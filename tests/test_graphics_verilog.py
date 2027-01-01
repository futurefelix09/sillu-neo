"""Checks the Verilog graphics part against the Python one: every pixel, every depth."""
import re
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from draw_3d import scene, spinning_cube
from graphics.gpu import DEPTH_TOP, SUB, Gpu, turning
from graphics.pictures import Glued, Pictures, crate, letters, road
from graphics.shapes import ball, cube, floor, glued_box, ring, whole
from hardware.graphics import CLEAR, DESIGN, VerilogGpu
from hardware.verilog import BUILD, HERE, PROJECT, TOOLS, run_tool

RANDOM = (np.random.default_rng(0).integers(0, 16, (64, 64)),
          np.random.default_rng(1).integers(0, 256, (16, 3)).tolist())
PICTURES = Pictures([crate(), road(), letters(), RANDOM])


def loose(rng, corners, triangles, order="any"):
    """A shape without any sense, to test the order of things: which corners each triangle
    uses is random, or it is the "last" ones first."""
    ways = rng.normal(size=(corners, 3))
    ways /= np.linalg.norm(ways, axis=1)[:, None]
    which = rng.integers(0, corners, (triangles, 3))
    if order == "last":
        which = np.maximum(corners - 1 - np.arange(3 * triangles).reshape(-1, 3), 0)
    return (rng.integers(-2500, 2500, (corners, 3)), np.rint(ways * 16384).astype(np.int64), which,
            [tuple(c) for c in rng.integers(0, 256, (triangles, 3)).tolist()])


@unittest.skipUnless(TOOLS.exists(), "needs the chip design tools")
class GraphicsCircuitTests(unittest.TestCase):
    def compare(self, jobs, size=(160, 120), words=4096, gates=False, painters=8, pictures=None, slow=True):
        """Each job draws on the gpu it gets. Returns pairs (Verilog, Python). The circuits
        run on both simulators: Icarus (if slow), and our own fast one."""
        first = VerilogGpu(*size, words, painters, pictures)
        turbo = None if gates else first.turbo()
        simulator = first.build(first.gates() if gates else None) if slow else turbo

        def one(job):
            pair = VerilogGpu(*size, words, painters, pictures), Gpu(*size, painters, pictures)
            for gpu in pair:
                job(gpu)
            ticks = pair[0].run(simulator)
            if turbo and slow:
                depth, colour = pair[0].depth, pair[0].colour
                self.assertEqual(pair[0].run(turbo), ticks)
                self.assertTrue(np.array_equal(pair[0].depth, depth))
                self.assertTrue(np.array_equal(pair[0].colour, colour))
            return pair
        with ThreadPoolExecutor(2) as pool:
            pairs = list(pool.map(one, jobs))
        for circuit, python in pairs:
            self.assertTrue(np.array_equal(circuit.depth, python.depth))
            self.assertTrue(np.array_equal(circuit.colour, python.colour))
        return pairs

    def test_cube_and_scene(self):
        pairs = self.compare([lambda g, j=job, t=turn: j(g, t) for job, turn in
                              ((spinning_cube, 0), (spinning_cube, 0.2), (scene, 0.1), (scene, 0.3))])
        for circuit, python in pairs:  # the speeds that Python reports are right
            self.assertLessEqual(abs(circuit.ticks - python.ticks), 3)

    def test_every_number_of_painters(self):
        for painters in (1, 2, 4):
            for circuit, python in self.compare([lambda g: scene(g, 0.2)], (80, 60), painters=painters):
                self.assertLessEqual(abs(circuit.ticks - python.ticks), 3)

    def test_many_painters(self):
        """16 and 32 painters, also for a picture that fills a whole monitor."""
        def job(seed):
            def draw(gpu):
                rng = np.random.default_rng(seed)
                gpu.clear(rng.integers(0, 256, 3), rng.integers(0, 256, 3))
                gpu.draw(glued_box(1, 1, 1, 3), turning(*rng.uniform(0, 360, 3)), (*rng.uniform(-1, 1, 2), 3))
                gpu.draw(ball(0.8, rows=7, columns=9), turning(), (*rng.uniform(-2, 2, 2), rng.uniform(2, 5)))
                for i in range(12):
                    size = rng.choice([20, 90, 2 * gpu.width]) * SUB
                    corners = rng.integers(-20 * SUB, gpu.width * SUB, 2) + rng.integers(0, size, (3, 2))
                    colour = (Glued(3, [tuple(p) for p in rng.integers(0, 16, (3, 2)).tolist()], bool(i % 4 == 0))
                              if i % 2 else tuple(rng.integers(0, 256, 3)))
                    gpu.triangle(corners, rng.integers(1, DEPTH_TOP + 1, 3), rng.integers(0, 256, 3), colour)
                gpu.sprite(int(rng.integers(0, 900)), 300, 700, 9, 2)
            return draw
        for painters, size, slow in ((16, (96, 64), True), (32, (160, 90), True), (32, (800, 600), False)):
            pairs = self.compare([job(s) for s in range(3)], size, painters=painters, pictures=PICTURES, slow=slow)
            self.assertGreater(min(p.painted for _, p in pairs), 1000)
            for circuit, python in pairs:
                self.assertLessEqual(abs(circuit.ticks - python.ticks), 10)

    def test_sides_with_four_corners(self):
        """Real sides, and also senseless ones: the fourth corner may be anywhere."""
        def job(seed):
            def draw(gpu):
                rng = np.random.default_rng(seed)
                for i in range(5):
                    shape = [glued_box(0.6, 0.4, 0.5, i % 4), cube(0.6), floor(2, 3, 1), ball(0.7, rows=6, columns=8)][i % 4]
                    gpu.draw(whole(shape), turning(*rng.uniform(0, 360, 3)), (*rng.uniform(-1, 1, 2), rng.uniform(1.5, 6)))
                corners, ways, which, colours = loose(rng, 40, 12)
                fourth = np.minimum(which[:, 2] + rng.integers(0, 32, 12), 39)
                colours[::3] = [Glued(3, [tuple(p) for p in rng.integers(0, 16, (3, 2)).tolist()])] * 4
                gpu.draw((corners, ways, np.column_stack([which, fourth]), colours), turning(*rng.uniform(0, 360, 3)), (0, 0, 3))
            return draw
        for painters, slow in ((1, False), (2, False), (4, False), (8, True), (16, False), (32, True)):
            for circuit, python in self.compare([job(s) for s in range(4)], (96, 64), painters=painters,
                                                pictures=PICTURES, slow=slow):
                self.assertLessEqual(abs(circuit.ticks - python.ticks), 6)
                self.assertGreater(python.painted, 1000)

    def test_ground(self):
        """A second background from any row down. Something small on it, so both must be kept."""
        def job(row, seed):
            def draw(gpu):
                rng = np.random.default_rng(seed)
                gpu.clear(rng.integers(0, 256, 3), rng.integers(0, 256, 3),
                          row and (row, rng.integers(0, 256, 3), rng.integers(0, 256, 3)))
                gpu.draw(cube(0.4), turning(20, 30, 0), (0, 0, 5))
            return draw
        for painters, slow in ((1, False), (8, True), (32, False)):
            jobs = [job(row, i) for i, row in enumerate((1, 2, 31, 32, 62, 63, None))]
            for circuit, python in self.compare(jobs, (96, 64), painters=painters, slow=slow):
                self.assertLessEqual(abs(circuit.ticks - python.ticks), 6)

    def test_flat_triangles_of_all_kinds(self):
        """Big, tiny, very thin, backwards, and partly or fully off the screen."""
        def job(seed):
            def draw(gpu):
                rng = np.random.default_rng(seed)
                for i in range(100):
                    if i % 10 == 9:  # as far out as the numbers can go
                        corners = rng.integers(-32768, 32768, (3, 2))
                    else:
                        size = rng.choice([2, 10, 60]) * SUB
                        corners = rng.integers(-20 * SUB, 80 * SUB, 2) + rng.integers(0, size, (3, 2))
                        if i % 10 == 8:
                            corners[2] = corners[0] + (corners[1] - corners[0]) // 2 + 1
                    gpu.triangle(corners, rng.integers(1, DEPTH_TOP + 1, 3), rng.integers(0, 256, 3),
                                 tuple(rng.integers(0, 256, 3)))
            return draw
        pairs = [pair for painters in (8, 1)
                 for pair in self.compare([job(seed) for seed in range(8)], (64, 48), painters=painters)]
        self.assertGreater(sum(p.painted for _, p in pairs), 5000)

    def test_shapes_anywhere(self):
        """Also too close, behind the camera and far off the screen."""
        def job(seed):
            def draw(gpu):
                rng = np.random.default_rng(seed)
                gpu.clear(rng.integers(0, 256, 3), rng.integers(0, 256, 3))
                for shape in (ball(rng.uniform(0.2, 1), rows=6, columns=9), cube(rng.uniform(0.2, 1)),
                              ring(1, 0.3, rows=8, columns=6)):
                    gpu.draw(shape, turning(*rng.uniform(0, 360, 3)),
                             (*rng.uniform(-3, 3, 2), rng.uniform(-1, 7)))
                gpu.draw(cube(0.5), turning(), (rng.uniform(-100, 100), 0, 1.1))
            return draw
        pairs = self.compare([job(seed) for seed in range(16)], (80, 60))
        self.assertGreater(sum(p.painted for _, p in pairs), 5000)

    def test_extremely_far_to_the_side(self):
        """So far that the screen position does not fit in the divider's answer."""
        def draw(gpu):
            rng = np.random.default_rng(0)
            tiny = cube(0.04)
            for _ in range(200):
                gpu.draw(tiny, turning(), (*rng.uniform(-120, 120, 2), rng.uniform(0.55, 0.7)))
        self.compare([draw], (320, 240))

    def test_glued_pictures_in_a_scene(self):
        """A road with crates, seen from many places. Also checks the speed prediction."""
        def job(seed):
            def draw(gpu):
                rng = np.random.default_rng(seed)
                for i in range(6):
                    gpu.draw(floor(3, 6, 1), turning(0, rng.uniform(-20, 20), 0), (0, -1.6, 1.0 + 6 * i))
                for _ in range(4):
                    gpu.draw(glued_box(*rng.uniform(0.3, 1, 3), 0), turning(*rng.uniform(0, 360, 3)),
                             (*rng.uniform(-3, 3, 2), rng.uniform(1, 12)))
            return draw
        for painters in (8, 4):
            for circuit, python in self.compare([job(s) for s in range(4)], painters=painters,
                                                pictures=PICTURES):
                self.assertLessEqual(abs(circuit.ticks - python.ticks), 6)
                self.assertGreater(python.painted, 5000)

    def test_glued_triangles_of_all_kinds(self):
        def job(seed):
            def draw(gpu):
                rng = np.random.default_rng(seed)
                for i in range(100):
                    size = rng.choice([3, 20, 80]) * SUB
                    corners = rng.integers(-20 * SUB, 80 * SUB, 2) + rng.integers(0, size, (3, 2))
                    if i % 10 == 9:
                        corners = rng.integers(-32768, 32768, (3, 2))
                    glued = Glued(int(rng.integers(0, 4)), rng.integers(0, 16, (3, 2)).tolist(), i % 2 == 0)
                    gpu.triangle(corners, rng.integers(1, DEPTH_TOP + 1, 3), rng.integers(0, 256, 3),
                                 glued if i % 3 else (250, 90, 30))
            return draw
        for painters in (8, 1, 2):
            pairs = self.compare([job(seed) for seed in range(4)], (64, 48), painters=painters,
                                 pictures=PICTURES)
            self.assertGreater(sum(p.painted for _, p in pairs), 3000)

    def test_quick_share(self):
        """The divider for glued pictures, on its own, also far outside the picture."""
        rng = np.random.default_rng(0)
        bottom = np.concatenate([rng.integers(1, 1 << 16, 3000), rng.integers(1, 40, 1000), [1, 1, 65535, 65535]])
        top = np.concatenate([(bottom[:3000] * rng.uniform(-6, 6, 3000)).astype(int),
                              rng.integers(-1 << 19, 1 << 19, 1000), [-1 << 19, (1 << 19) - 1] * 2])
        top = np.clip(top, -1 << 19, (1 << 19) - 1)
        BUILD.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=BUILD) as folder:
            questions, program = Path(folder) / "questions.hex", Path(folder) / "share.vvp"
            questions.write_text("\n".join(f"{(t & 0xFFFFF) << 16 | b:09x}"
                                           for t, b in zip(top.tolist(), bottom.tolist())))
            files = [p for p in DESIGN if p.name == "pictures.v"]
            run_tool("iverilog", "-g2005", "-s", "test_share", f"-Ptest_share.COUNT={len(top)}", "-o", program,
                     HERE / "graphics" / "test_share.v", *files)
            said = run_tool("vvp", "-n", program, f"+questions={questions.relative_to(PROJECT).as_posix()}")
        moved = np.maximum(top + 4 * bottom, 0)
        expected = np.where(moved >= 8 * bottom, 32767, (moved << 12) // bottom)
        self.assertEqual([int(n) for n in re.findall(r"^(\d+)\s*$", said, re.M)], expected.tolist())

    def test_dividing_with_short_answers(self):
        """The painter's divider stops early if the answer is small. It must still be right."""
        BUILD.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=BUILD) as folder:
            program = Path(folder) / "divide.vvp"
            run_tool("iverilog", "-g2005", "-s", "test_divide", "-Ptest_divide.COUNT=40000", "-o", program,
                     HERE / "graphics" / "test_divide.v", HERE / "graphics" / "divide.v")
            wrong, _, *kinds = map(int, re.findall(r"\d+", run_tool("vvp", "-n", program).split("WRONG")[1])[:5])
        self.assertEqual(wrong, 0)
        self.assertGreater(min(kinds), 3000)

    def test_two_triangles_are_prepared_at_once(self):
        """Tiny, huge, glued, flat and hidden triangles in any order: each must keep its own
        numbers at both stations, also when it has to wait for a long division."""
        def job(seed):
            def draw(gpu):
                rng = np.random.default_rng(seed)
                for i in range(60):
                    size = int(rng.choice([24, 60, 200, 3000]))
                    middle = rng.integers(0, 80 * SUB, 2)
                    corners = middle + rng.integers(-size, size + 1, (3, 2))
                    colour = tuple(rng.integers(0, 256, 3).tolist())
                    if rng.integers(0, 2):
                        colour = Glued(int(rng.integers(0, 4)), tuple(map(tuple, rng.integers(0, 16, (3, 2)).tolist())),
                                       bool(rng.integers(0, 2)))
                    light = rng.integers(0, 256, 3) if i % 3 else np.array([200] * 3)
                    gpu.triangle(corners, rng.integers(1, DEPTH_TOP + 1, 3), light, colour)
                gpu.draw(loose(rng, 60, 80), turning(*rng.uniform(0, 360, 3)), (0, 0, 2))
            return draw
        for circuit, python in self.compare([job(seed) for seed in range(10)], (80, 60), pictures=PICTURES):
            self.assertLessEqual(abs(circuit.ticks - python.ticks), 6)

    def test_old_pictures_never_come_back(self):
        """Clearing only makes the stamps old, and their numbers repeat after 8 pictures here."""
        def job(empty):
            def draw(gpu):
                everywhere = np.array([[-900, -900], [4000, -900], [-900, 4000]])
                gpu.triangle(everywhere, np.array([60000] * 3), np.array([255] * 3), (250, 90, 30))
                for i in range(empty):      # some pictures with one small triangle, then one last
                    if isinstance(gpu, VerilogGpu):
                        gpu.commands += [CLEAR, 0x102030, 0x405060]
                    else:
                        gpu.clear((16, 32, 48), (64, 80, 96))
                    x = (i * 37 + empty * 11) % 50 * SUB
                    if i % 3 == 0 or i == empty - 1:
                        gpu.triangle(np.array([[x, 80], [x + 150, 90], [x, 400]]), np.array([9000 - i] * 3),
                                     np.array([255] * 3), (20, 200, 90))
            return draw
        self.compare([job(empty) for empty in (*range(1, 20), 24, 25, 33)], (64, 48))

    def test_short_commands(self):
        """Shapes turned like the one before, and small pieces of a picture, mixed with the rest."""
        def job(seed):
            def draw(gpu):
                rng = np.random.default_rng(seed)
                gpu.draw(cube(0.5), turning(*rng.uniform(0, 360, 3)), (-1, 0, 5))
                for i in range(40):
                    where = (*rng.uniform(-2, 2, 2), rng.uniform(3, 7))
                    shape = [cube(0.4), ball(0.4, rows=5, columns=6)][i % 2]
                    kind = rng.integers(0, 6)
                    if kind < 2:
                        gpu.draw(shape, None, where)
                    elif kind == 2:
                        gpu.draw(shape, turning(*rng.uniform(0, 360, 3)), where)
                    elif kind == 3:
                        gpu.triangle(rng.integers(0, 80 * SUB, (3, 2)), rng.integers(1, DEPTH_TOP + 1, 3),
                                     rng.integers(0, 256, 3), tuple(rng.integers(0, 256, 3)))
                    else:               # also partly off the screen, and at the picture's edges
                        gpu.sprite(*rng.integers(-200, 80 * SUB, 2).tolist(), int(rng.integers(1, 400)),
                                   int(rng.choice([7, 56, 63, rng.integers(0, 64)])), int(rng.integers(0, 4)), i % 3 > 0)
            return draw
        for painters in (8, 1):
            pairs = self.compare([job(seed) for seed in range(6)], (80, 60), 8192, painters=painters, pictures=PICTURES)
            for circuit, python in pairs:
                self.assertLessEqual(abs(circuit.ticks - python.ticks), 6)
                self.assertGreater(python.painted, 2000)

    def test_the_next_shape_does_not_wait(self):
        """Corners of a shape are moved while the triangles of the one before are painted.
        Triangles must wait for exactly their own corners, whatever the sizes and order."""
        def job(seed):
            def draw(gpu):
                rng = np.random.default_rng(seed)
                for i in range(30):
                    # The big ones do not fit in the corner memory together.
                    size = int(rng.choice([1, 2, 3, 12, 40])) if seed % 2 else [1, 30, 200, 350][rng.integers(4)]
                    triangles = int(rng.choice([0, 1, 2, 9, 25]))
                    shape = loose(rng, size, triangles, ["any", "last"][i % 2])
                    turn = turning(*rng.uniform(0, 360, 3)) if i % 3 == 0 else None
                    gpu.draw(shape, turn, (*rng.uniform(-2, 2, 2), rng.uniform(1, 9)))
                    if rng.integers(0, 5) == 0:
                        gpu.sprite(*rng.integers(0, 60 * SUB, 2).tolist(), 128, int(rng.integers(0, 64)), 2)
                    if rng.integers(0, 5) == 0:
                        gpu.triangle(rng.integers(0, 80 * SUB, (3, 2)), rng.integers(1, DEPTH_TOP + 1, 3),
                                     rng.integers(0, 256, 3), (200, 100, 50))
            return draw
        for circuit, python in self.compare([job(seed) for seed in range(8)], (80, 60), 32768, pictures=PICTURES):
            self.assertLessEqual(abs(circuit.ticks - python.ticks), 6)

    def test_the_biggest_shapes_right_after_each_other(self):
        """512 corners fill the whole corner memory, so the next shape must wait for room."""
        def draw(gpu):
            rng = np.random.default_rng(5)
            for i, size in enumerate((512, 512, 1, 511, 2, 300, 300, 512)):
                gpu.draw(loose(rng, size, 12, ["any", "last"][i % 2]), turning(i * 40, 9, 0), (0, 0, 3))
        for circuit, python in self.compare([draw], (80, 60), 16384):
            self.assertLessEqual(abs(circuit.ticks - python.ticks), 6)

    def test_a_wrong_corner_number_does_not_stop_the_chip(self):
        rng = np.random.default_rng(6)
        corners, ways, which, colours = loose(rng, 6, 5)
        gpu = VerilogGpu(80, 60)
        gpu.draw((corners, ways, which + 100, colours), turning(), (0, 0, 5))
        gpu.draw(cube(), turning(20, 30, 0), (0, 0, 5))
        self.assertLess(gpu.run(), 5000)

    def test_a_new_background_keeps_the_turn(self):
        def draw(gpu):
            gpu.draw(cube(), turning(20, 40, 0), (0, 0, 5))
            if isinstance(gpu, VerilogGpu):
                gpu.commands += [CLEAR, 0x102030, 0x405060]
            else:
                gpu.clear((16, 32, 48), (64, 80, 96))
            gpu.draw(cube(0.6), None, (1, 0, 5))
        self.compare([draw], (80, 60))

    def test_the_first_shape_must_say_how_it_is_turned(self):
        """Python complains. The circuit ends the drawing there."""
        with self.assertRaisesRegex(ValueError, "turned"):
            Gpu().draw(cube(), None, (0, 0, 5))

        def draw(gpu):
            gpu.sprite(160, 160, 256, 9, 2)
            if isinstance(gpu, VerilogGpu):
                gpu.draw(cube(), None, (0, 0, 5))
                gpu.triangle(np.array([[0, 0], [900, 0], [0, 900]]), np.array([9000] * 3), np.array([255] * 3), (9, 200, 9))
        self.compare([draw], (80, 60), pictures=PICTURES)

    def test_bigger_picture(self):
        self.compare([lambda g: scene(g, 0.15)], (320, 240))

    def test_plain_gates_draw_the_same(self):
        """What Yosys makes of the design, not just the design as written."""
        def job(gpu):
            gpu.draw(cube(), turning(25, 40, 0), (0, 0, 4.5))
            gpu.draw(cube(0.3), None, (0.5, 0.5, 3))
            gpu.sprite(30, 200, 128, 63, 2)
            gpu.triangle(np.array([[20, 10], [300, 90], [60, 350]]), np.array([9, 60000, 30000]),
                         np.array([255, 0, 130]), (250, 120, 10))
            gpu.triangle(np.array([[200, 100], [500, 120], [300, 380]]), np.array([65535, 30000, 40000]),
                         np.array([255, 200, 130]), Glued(2, ((0, 0), (15, 3), (4, 15)), True))
        self.compare([job], (32, 24), 256, gates=True, painters=4, pictures=PICTURES)


if __name__ == "__main__":
    unittest.main()
