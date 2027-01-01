"""Checks the 3D graphics part of Sillu Neo."""
import unittest

import numpy as np

from graphics.gpu import DEPTH_TOP, FINE, NEAR, ONE, SUB, Gpu, to_565, turning
from graphics.pictures import Glued, Pictures, crate, road
from graphics.shapes import ball, cube, floor, glued_box, ring, whole


def slow_triangle(gpu, screen, depth, bright, colour):
    """The same painter, one pixel at a time and with additions only, as hardware does it."""
    (x0, y0), (x1, y1), (x2, y2) = screen.tolist()
    area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
    if area <= 0:
        return
    left, top = max(min(x0, x1, x2) // SUB, 0), max(min(y0, y1, y2) // SUB, 0)
    right = min(max(x0, x1, x2) // SUB, gpu.width - 1)
    bottom = min(max(y0, y1, y2) // SUB, gpu.height - 1)
    px, py = left * SUB + SUB // 2, top * SUB + SUB // 2
    values = []  # value at the first pixel, step to the right, step down, smallest allowed
    for ax, ay, bx, by in ((x0, y0, x1, y1), (x1, y1, x2, y2), (x2, y2, x0, y0)):
        dx, dy = bx - ax, by - ay
        values.append([dx * (py - ay) - dy * (px - ax), -dy * SUB, dx * SUB,
                       0 if dy < 0 or dy == 0 and dx > 0 else 1])
    for v0, v1, v2 in (depth.tolist(), bright.tolist()):
        a = (((v1 - v0) * (y2 - y0) - (v2 - v0) * (y1 - y0)) * SUB << FINE) // area
        b = (((v2 - v0) * (x1 - x0) - (v1 - v0) * (x2 - x0)) * SUB << FINE) // area
        values.append([(v0 << FINE) + (a * (px - x0) + b * (py - y0)) // SUB, a, b, None])
    row = [v[0] for v in values]
    for y in range(top, bottom + 1):
        now = list(row)
        for x in range(left, right + 1):
            if all(n >= v[3] for n, v in zip(now[:3], values)):
                near = min(max(now[3] >> FINE, 1), DEPTH_TOP)
                if near > gpu.depth[y, x]:
                    light = min(max(now[4] >> FINE, 0), 255)
                    gpu.depth[y, x] = near
                    gpu.colour[y, x] = to_565([c * light // 255 for c in colour])
            now = [n + v[1] for n, v in zip(now, values)]
        row = [n + v[2] for n, v in zip(row, values)]


class PainterTests(unittest.TestCase):
    def test_same_as_one_pixel_at_a_time(self):
        rng = np.random.default_rng(0)
        fast, slow = Gpu(48, 36), Gpu(48, 36)
        for _ in range(400):  # big, tiny and partly off the screen
            size = rng.choice([3, 20, 60]) * SUB
            corners = rng.integers(-10 * SUB, 50 * SUB, 2) + rng.integers(0, size, (3, 2))
            depth, bright = rng.integers(1, DEPTH_TOP + 1, 3), rng.integers(0, 256, 3)
            for gpu, paint in ((fast, fast.triangle), (slow, lambda *a: slow_triangle(slow, *a))):
                paint(corners, depth, bright, (250, 180, 90))
        self.assertGreater(fast.painted, 1000)
        self.assertTrue(np.array_equal(fast.depth, slow.depth))
        self.assertTrue(np.array_equal(fast.colour, slow.colour))

    def test_neighbours_leave_no_gaps_and_never_overlap(self):
        rng = np.random.default_rng(1)
        for _ in range(30):  # a fan of triangles around one point fills a square exactly
            middle = rng.integers(5 * SUB, 35 * SUB, 2)
            edge = [(2, 2), (rng.integers(3, 38), 2), (38, 2), (38, rng.integers(3, 38)), (38, 38),
                    (rng.integers(3, 38), 38), (2, 38), (2, rng.integers(3, 38))]
            count = np.zeros((40, 40), dtype=int)
            for a, b in zip(edge, edge[1:] + edge[:1]):
                gpu = Gpu(40, 40)
                gpu.triangle(np.array([middle, np.array(a) * SUB, np.array(b) * SUB]),
                             np.full(3, 9), np.full(3, 255), (255, 255, 255))
                count += gpu.depth > 0
            wanted = np.zeros((40, 40), dtype=int)
            wanted[2:38, 2:38] = 1
            self.assertTrue(np.array_equal(count, wanted))


class GluedPictureTests(unittest.TestCase):
    """The right dot at the right place, compared with exact maths."""

    def test_perspective_is_right(self):
        # A picture whose dot colours tell where on the picture we are.
        down, across = np.mgrid[0:64, 0:64]
        grey = [(16 * i, 16 * i, 16 * i) for i in range(16)]
        pictures = Pictures([(across // 4, grey), (down // 4, grey)])
        for number in (0, 1):
            gpu = Gpu(320, 240, pictures=pictures)
            gpu.light = np.array([0, 16384, 0])                # straight from above: full light
            gpu.draw(floor(3, 20, number), turning(), (0, -1.5, 1.2))
            y, x = np.nonzero(gpu.depth)
            away = 1.5 * 300 / (y + 0.5 - 120)                 # where this pixel looks at the floor
            place = ((x + 0.5 - 160) * away / 300 + 3) / 6 if number == 0 else 1 - (away - 1.2) / 20
            found = gpu.picture()[y, x, 0] / 16                 # rounded down, so 0 to 1 less
            error = found - place * 16 + 0.5
            self.assertGreater(len(error), 20000)
            self.assertLess(np.percentile(abs(error), 99), 1.0)
            self.assertLess(abs(error.mean()), 0.3)

    def test_ground(self):
        gpu = Gpu(32, 40)
        gpu.clear((255, 0, 0), (255, 0, 0), (10, (0, 255, 0), (0, 0, 255)))
        seen = gpu.picture().astype(int)
        self.assertTrue((seen[:10] == (255, 0, 0)).all())
        self.assertEqual(seen[10, 0].tolist(), [0, 255, 0])
        self.assertTrue((np.diff(seen[10:, 0, 2]) >= 0).all() and 150 < seen[-1, 0, 2] < 220)  # 29 rows of 40
        for row in (0, 40):
            with self.assertRaisesRegex(ValueError, "ground"):
                gpu.clear(ground=(row, (0, 0, 0), (0, 0, 0)))

    def test_four_corners_look_like_two_triangles(self):
        """The same pixels, almost the same colours, and in less time."""
        dots = np.random.default_rng(0).integers(1, 16, (64, 64))
        pictures = Pictures([(dots, [(17 * i,) * 3 for i in range(16)])])
        for shape, least in ((cube(), 6), (glued_box(1, 0.6, 0.8, 0), 6), (ball(), 100), (floor(2, 3, 0), 1)):
            joined = whole(shape)
            self.assertLessEqual(len(joined[2]), max(least, 0.6 * len(shape[2])))
            for turn in ((20, 40, 0), (70, 10, 30), (0, 0, 0)):
                both = Gpu(192, 160, 32, pictures), Gpu(192, 160, 32, pictures)
                for gpu, some in zip(both, (shape, joined)):
                    gpu.draw(some, turning(*turn), (0, -0.2, 4))
                old, new = both
                self.assertLess(((old.depth > 0) != (new.depth > 0)).mean(), 0.0005)
                off = abs(old.picture().astype(int) - new.picture()).max(axis=2)
                self.assertLess((off > 40).mean(), 0.01)
                self.assertLessEqual(new.ticks, old.ticks)

    def test_only_sides_that_fit_are_joined(self):
        """Not flat, another colour, another light, or a picture that jumps: stay two triangles."""
        def count(corners=((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)), ways=((0, 0, 1),) * 4, paint=((9, 9, 9),) * 2):
            return len(whole((np.array(corners) * 4096, np.array(ways) * 16384, np.array([(0, 1, 2), (0, 2, 3)]), list(paint)))[2])
        glue = [Glued(0, ((0, 0), (15, 0), (15, 15))), Glued(0, ((0, 0), (15, 15), (0, 15)))]
        self.assertEqual(count(), 1)
        self.assertEqual(count(paint=glue), 1)
        self.assertEqual(count(corners=((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 1))), 2)
        self.assertEqual(count(ways=((0, 0, 1),) * 3 + ((1, 0, 0),)), 2)
        self.assertEqual(count(paint=((9, 9, 9), (9, 9, 8))), 2)
        for other in (Glued(1, glue[1].places), Glued(0, glue[1].places, True), Glued(0, ((0, 0), (15, 15), (4, 15))), (9, 9, 9)):
            self.assertEqual(count(paint=(glue[0], other)), 2)

    def test_see_through(self):
        dots = np.zeros((64, 64), dtype=int)
        dots[:32] = 1
        pictures = Pictures([(dots, [(0, 0, 0), (255, 255, 255)])])
        square = np.array([[0, 0], [32, 0], [32, 32], [0, 32]]) * SUB
        for see_through, painted in ((True, 512), (False, 1024)):
            gpu = Gpu(32, 32, pictures=pictures)
            places = ((0, 0), (15, 0), (15, 15), (0, 15))
            for t in ((0, 1, 2), (0, 2, 3)):
                gpu.triangle(square[list(t)], np.full(3, 60000), np.full(3, 255),
                             Glued(0, tuple(places[i] for i in t), see_through))
            self.assertEqual(gpu.painted, painted)
            self.assertTrue((gpu.picture()[:16] == 255).all())

    def test_small_pictures_are_sharp_at_every_place(self):
        """A letter that begins in the middle of a group of pixels must look the same."""
        dots = np.random.default_rng(0).integers(1, 16, (64, 64))
        pictures = Pictures([(dots, [(17 * i,) * 3 for i in range(16)])])
        for painters in (8, 2):
            for x in range(9):
                gpu = Gpu(32, 32, painters, pictures)
                a, b, c, d = np.array([(x, 3), (x + 8, 3), (x + 8, 11), (x, 11)]) * SUB
                for corners, places in (((a, b, c), ((0, 0), (2, 0), (2, 2))), ((a, c, d), ((0, 0), (2, 2), (0, 2)))):
                    gpu.triangle(np.array(corners), np.full(3, DEPTH_TOP), np.full(3, 255), Glued(0, places))
                self.assertTrue(np.array_equal(gpu.colour[3:11, x:x + 8],
                                               to_565(pictures.colours[0][dots[:8, :8]])), (painters, x))

    def test_every_side_of_a_box_shows_its_picture_upright(self):
        # Red at the top left, green at the top right, blue below.
        dots = np.full((64, 64), 3)
        dots[:32, :32], dots[:32, 32:] = 1, 2
        pictures = Pictures([(dots, [(0, 0, 0), (255, 0, 0), (0, 255, 0), (0, 0, 255)])])
        box = glued_box(1, 1, 1, 0)
        for turn in [(0, a, 0) for a in range(0, 360, 90)] + [(90, 0, 0), (-90, 0, 0)]:
            gpu = Gpu(64, 64, pictures=pictures)
            gpu.draw(box, turning(*turn), (0, 0, 5))
            seen = gpu.picture()
            self.assertEqual([int(seen[y, x].argmax()) for y, x in ((24, 24), (24, 40), (40, 24), (40, 40))],
                             [0, 1, 2, 2], turn)

    def test_pictures_are_checked(self):
        with self.assertRaisesRegex(ValueError, "room"):
            Pictures([crate(), road()], room=1)
        with self.assertRaisesRegex(ValueError, "64x64"):
            Pictures([(np.zeros((8, 8), int), [(0, 0, 0)])])


class SceneTests(unittest.TestCase):
    def test_corners_land_where_exact_maths_puts_them(self):
        turn, place = turning(20, 35, 50), np.array([0.3, -0.2, 4.0])
        gpu, seen = Gpu(320, 240), []
        gpu._triangle = lambda screen, *_: seen.extend(screen.tolist())
        shape = cube(0.7)
        gpu.draw(shape, turn, place)
        x, y, z = (shape[0] / ONE @ (turn / 16384).T).T
        exact = np.stack([160 + 300 * (x + 0.3) / (4 - z), 120 - 300 * (y - 0.2) / (4 - z)], axis=1)
        self.assertEqual(len(seen), 36)
        for found in np.array(seen) / SUB:
            self.assertLess(abs(exact - found).max(axis=1).min(), 0.3)

    def test_order_does_not_matter(self):
        jobs = [(ball(0.8), turning(10, 20, 0), (0, 0, 4)), (ring(1.1), turning(40, 0, 10), (0, 0, 4)),
                (cube(0.5), turning(30, 30, 0), (0.6, 0.2, 3.6))]
        pictures = []
        for order in (jobs, jobs[::-1]):
            gpu = Gpu()
            for job in order:
                gpu.draw(*job)
            pictures.append(gpu)
        self.assertTrue(np.array_equal(pictures[0].depth, pictures[1].depth))
        # Where two surfaces are exactly as near, the first one stays.
        self.assertGreater((pictures[0].colour == pictures[1].colour).mean(), 0.995)

    def test_near_hides_far_and_backs_are_not_drawn(self):
        near, far = (cube(0.5, [c] * 6) for c in ((255, 0, 0), (0, 0, 255)))
        gpu = Gpu()
        gpu.draw(near, turning(), (0, 0, 3))
        gpu.draw(far, turning(), (0, 0, 5))
        red, _, blue = gpu.picture()[60, 80]
        self.assertGreater(red, 100)
        self.assertEqual(blue, 0)
        alone = Gpu()
        alone.draw(near, turning(), (0, 0, 3))  # straight on, only the front side is seen
        self.assertEqual(alone.painted, (alone.depth > 0).sum())
        self.assertEqual(len(np.unique(alone.depth)), 2)

    def test_closed_shapes_have_no_holes(self):
        for shape in (cube(), ball(1.0)):
            for angle in range(0, 360, 40):
                gpu = Gpu()
                gpu.draw(shape, turning(angle, 2 * angle + 7, 13), (0, 0, 5))
                for row in gpu.depth > 0:
                    spots = np.flatnonzero(row)
                    if len(spots):
                        self.assertTrue(row[spots[0]:spots[-1] + 1].all())

    def test_too_close_or_behind_the_camera(self):
        gpu = Gpu()
        gpu.draw(cube(), turning(), (0, 0, -4))
        gpu.draw(cube(), turning(), (0, 0, 1 + NEAR / ONE / 2))
        self.assertEqual(gpu.painted, 0)

    def test_more_painters_same_picture_less_time(self):
        one, many = Gpu(painters=1), Gpu(painters=8)
        for gpu in (one, many):
            gpu.draw(cube(), turning(25, 30, 0), (0, 0, 5))
        self.assertTrue(np.array_equal(one.colour, many.colour))
        self.assertLess(4 * many.ticks, one.ticks)     # preparing does not get faster
        with self.assertRaisesRegex(ValueError, "painters"):
            Gpu(100, 80, painters=8)


if __name__ == "__main__":
    unittest.main()
