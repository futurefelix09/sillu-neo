"""Sillu Neo's graphics part: draws 3D shapes made of triangles.

It has two units, and both use whole numbers only, like real hardware:
  the mover:   turns and places each corner, lights it, and finds its spot on the screen
  the painter: finds the pixels inside each triangle, and hides what is behind

Whole numbers stand for fractions. ONE (4096) means 1.0 for places, and
TURN (16384) means 1.0 for turning, directions and light.
"""
import math

import numpy as np

from .pictures import Glued, Pictures, edge

ONE, TURN = 1 << 12, 1 << 14
SUB = 16            # corners are placed to 1/16 of a pixel
FINE = 12           # extra bits kept while a value changes across a triangle
NEAR = ONE // 2     # anything closer to the camera than this is not drawn
MOST_CORNERS = 512  # in one shape
DEPTH_TOP = 65535   # depth of the nearest possible point. 0 means empty
AMBIENT = 60        # light on the dark side, out of 255
HOP = 4             # the painters can hop over this many groups of pixels
LATE = 9            # ticks from finding a pixel to knowing its place on a picture

CLOCK_MHZ = 40      # what the light version reaches on a small or mid-size FPGA, an estimate


def turning(x=0.0, y=0.0, z=0.0):
    """A 3x3 grid of whole numbers that turns a shape. Angles in degrees.
    A normal computer or the processor makes it once per shape."""
    (sx, cx), (sy, cy), (sz, cz) = ((math.sin(math.radians(a)), math.cos(math.radians(a)))
                                    for a in (x, y, z))
    about_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    about_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    about_z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return np.rint(about_x @ about_y @ about_z * TURN).astype(np.int64)


class Gpu:
    """Also counts the ticks that the Verilog version needs. Its units work at the same time:
    while the triangles of one shape are painted, the corners of the next are moved already.
    _front is when the next command can be read, _moved when all corners so far are moved,
    _next when the last triangle went to the painter. A triangle is prepared at two stations,
    then painted: _prepare_free, _finish_free and _paint_free are when each can take another."""

    def __init__(self, width=160, height=120, painters=8, pictures=None):
        """painters: how many pixels next to each other it can paint in each tick.
        pictures: a Pictures set, to glue onto triangles."""
        if painters not in (1, 2, 4, 8, 16, 32) or width % painters:
            raise ValueError("there can be 1, 2, 4, 8, 16 or 32 painters, and the width must be a multiple")
        self.width, self.height, self.painters = width, height, painters
        self.pictures = pictures or Pictures()
        self.zoom = height * 5 // 4  # how strongly things shrink with distance
        light = np.array([-0.45, 0.6, 0.66])  # from the top left, behind the camera
        self.turn = None                # how the last shape was turned
        self.light = np.rint(light / np.linalg.norm(light) * TURN).astype(np.int64)
        self.clear()

    def clear(self, top=(12, 14, 34), bottom=(44, 52, 92), ground=None):
        """Start a new picture, with a background that fades from top to bottom. ground: a
        second background, (row, top, bottom), from that row down. Its "bottom" is the colour
        that it would have a whole screen further down. It costs almost no time."""
        share = np.arange(self.height)[:, None] * 256 // self.height
        rows = np.array(top) + ((np.array(bottom) - top) * share >> 8)
        self.colour = np.repeat(to_565(rows)[:, None], self.width, axis=1)
        self.depth = np.zeros((self.height, self.width), dtype=np.int64)
        if ground:
            row, *colours = ground
            if not 0 < row < self.height:
                raise ValueError("the ground must begin on the screen, below the first row")
            rows = np.array(colours[0]) + ((np.array(colours[1]) - colours[0]) * share[:self.height - row] >> 8)
            self.colour[row:] = to_565(rows)[:, None]
        self._front = 8 + self.height + (7 if ground else 0)    # it only notes the background of each row
        self._next = self._moved = self._saved = 0
        self._prepare_free = self._finish_free = self._paint_free = 0
        self._kept = 0                  # corners of the last shape
        self._taken = set()             # ticks in which the triangles use the memory
        self._finish()
        self.triangles = self.painted = 0

    # ---- The mover ----

    def draw(self, shape, turn, place):
        """Draw a shape. place: (right, up, away from the camera), 1.0 = one step.
        turn: None means the same as for the shape before, in the same list of commands.
        A "triangle" can have a fourth corner. Then it is a flat side with four corners, and
        the painters do it in one go."""
        words = 17 if turn is not None else 8       # how long the command is
        self.turn = turn = self.turn if turn is None else turn
        if turn is None:
            raise ValueError("the first shape must say how it is turned")
        corners, directions, triangles, colours = shape
        right, up, away = (round(p * ONE) for p in place)
        seen = corners @ turn.T >> 14
        x, y, z = seen[:, 0] + right, seen[:, 1] + up, away - seen[:, 2]
        safe = np.maximum(z, 1)
        screen = np.stack([self.width * SUB // 2 + self.zoom * SUB * x // safe,
                           self.height * SUB // 2 - self.zoom * SUB * y // safe], axis=1)
        depth = np.minimum(DEPTH_TOP * NEAR // safe, DEPTH_TOP)
        facing = np.clip((directions @ turn.T >> 14) @ self.light >> 14, 0, TURN)
        bright = AMBIENT + ((255 - AMBIENT) * facing >> 14)
        # First the command. Then its triangles wait until those of the last shape are gone.
        begun = self._read(self._read(self._front, 1) + 2, words - 1) + 2
        load = max(begun, self._next)
        fetched = [self._fetch(load + 2)] if triangles.size else []
        if len(triangles) > 1:
            fetched.append(self._fetch(fetched[0] + 1))
        # One corner every 10 ticks, if there is room: old corners stay until they are not needed.
        ready, start = [], 0
        for i in range(len(corners)):
            room = begun if self._kept + i < MOST_CORNERS else max(begun, load + 1)
            start = max(start + 10, room + 5) if i else self._read(room + 1, 3) + 2
            ready.append(start + 21)
        self._front = max(begun, start, load + 1) + 1
        self._moved = max(self._moved, start + 20)
        self._kept = len(corners)
        # Corners too close, or very far off the screen, cannot be drawn.
        usable = (z >= NEAR) & (abs(screen + 0.5) < 32768).all(axis=1)  # must fit in 16 bits
        for i, ((a, b, c, *d), colour) in enumerate(zip(triangles.tolist(), colours)):
            d = d[0] if d else c                # a triangle: the fourth corner is the third again
            time = taken = max(fetched[i], self._next)
            if i + 1 == len(fetched) < len(triangles):
                fetched.append(self._fetch(taken + 1))
            for corner in (a, c, b, d):         # it waits for each corner
                time = max(time + 1, ready[corner])
            self._next = time + 2
            if usable[[a, b, c, d]].all():
                # Front sides run anticlockwise. On the screen, y points down, so swap two.
                if isinstance(colour, Glued):
                    colour = colour._replace(places=[colour.places[i] for i in (0, 2, 1)])
                self._triangle(screen[[a, c, b]], depth[[a, c, b]], bright[[a, c, b]], colour, screen[d])
        self._finish()

    def _read(self, tick, words):
        """Read words of a command or a corner, from this tick on. The triangles go first.
        Returns the tick of the last one."""
        while True:
            words -= tick not in self._taken
            if not words:
                return tick
            tick += 1

    def _fetch(self, tick):
        """Read the two words of a triangle. Returns when they can be used."""
        self._taken |= {tick, tick + 1}
        return tick + 3

    def _wait(self):
        """Other commands wait until all shapes before them are on their way."""
        return max(self._read(self._front, 1) + 2, self._next + 1, self._moved)

    def _finish(self):
        self.ticks = max(self._wait() + 1, self._paint_free, self._saved)

    # ---- The painter ----

    def triangle(self, screen, depth, bright, colour):
        """Paint one triangle. screen: three corners in 1/16 pixels, clockwise."""
        self._next = self._front = self._wait() + 9
        self._triangle(screen, depth, bright, colour)
        self._finish()

    def sprite(self, x, y, size, which, number, see_through=True):
        """Put a small square piece of a picture on the screen, in front of everything, such
        as a letter. x, y (the top left corner) and size: in 1/16 pixels. which: the picture
        has 8 x 8 pieces, 0 to 63. The hardware makes its corners by itself."""
        def place(n):       # 15 stands for the far edge
            return 15 if n == 16 else n
        left, top = which % 8 * 2, which // 8 * 2
        right, under = place(left + 2), place(top + 2)
        self._next = self._front = self._wait() + 5
        self._triangle(np.array([(x, y), (x + size, y + size), (x, y + size)]), np.array([DEPTH_TOP] * 3),
                       np.array([255] * 3), Glued(number, ((left, top), (right, under), (left, under)), see_through),
                       (x + size, y))
        self._finish()

    def _triangle(self, screen, depth, bright, colour, fourth=None):
        """fourth: one more corner, between the first two. It only changes which pixels are
        inside. How depth, light and the picture change is known from the other three."""
        (x0, y0), (x1, y1), (x2, y2) = screen.tolist()
        x3, y3 = (x1, y1) if fourth is None else map(int, fourth)
        area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        self.triangles += 1
        self._next = max(self._next, self._prepare_free)
        self._prepare_free = self._next + 4
        if area <= 0:  # we are looking at its back
            return
        # The box of pixels around it, cut off at the edges of the screen.
        left, right = max(min(x0, x1, x2, x3) // SUB, 0), min(max(x0, x1, x2, x3) // SUB, self.width - 1)
        top, bottom = max(min(y0, y1, y2, y3) // SUB, 0), min(max(y0, y1, y2, y3) // SUB, self.height - 1)
        if left > right or top > bottom:
            return
        px = np.arange(left, right + 1) * SUB + SUB // 2  # the middle of each pixel
        py = (np.arange(top, bottom + 1) * SUB + SUB // 2)[:, None]

        # A pixel is inside if it is on the inner side of all edges. If it is exactly
        # on an edge, only top and left edges count, so neighbours never both paint it.
        # A triangle's fourth edge has no length. Then every pixel counts.
        inside = np.ones((len(py), len(px)), dtype=bool)
        edges, from_x = [], (left // self.painters * self.painters) * SUB + SUB // 2
        for ax, ay, bx, by in ((x0, y0, x3, y3), (x3, y3, x1, y1), (x1, y1, x2, y2), (x2, y2, x0, y0)):
            dx, dy = bx - ax, by - ay
            counts = dy < 0 or dy == 0 and dx >= 0
            inside &= dx * (py - ay) - dy * (px - ax) >= (0 if counts else 1)
            edges.append((dx * (py[:, 0] - ay) - dy * (from_x - ax) - (0 if counts else 1), -dy * SUB * self.painters))

        tops = []

        def across(values, columns=None):
            """The value at each pixel. It changes by the same step from pixel to pixel,
            so the hardware only needs additions."""
            columns = np.arange(len(px)) if columns is None else columns
            v0, v1, v2 = values.tolist()
            top_x = (v1 - v0) * (y2 - y0) - (v2 - v0) * (y1 - y0)
            top_y = (v2 - v0) * (x1 - x0) - (v1 - v0) * (x2 - x0)
            tops.extend((top_x, top_y))
            step_x, step_y = (top_x * SUB << FINE) // area, (top_y * SUB << FINE) // area
            start = (v0 << FINE) + ((step_x * int(px[0] - x0) + step_y * int(py[0, 0] - y0)) // SUB)
            return wrap(start + step_x * columns + step_y * np.arange(len(py))[:, None]) >> FINE

        spot = np.s_[top:bottom + 1, left:right + 1]
        near = np.clip(across(depth), 1, DEPTH_TOP)
        paint = inside & (near > self.depth[spot])
        light = np.clip(across(bright), 0, 255)
        divided = max(self._next + 8, self._finish_free)    # the start of the divisions
        self._prepare_free = divided + 4
        prepared = divided + 5 + divide_ticks(tops, area)
        if isinstance(colour, Glued):
            tops.clear()
            dots = self._look_up(colour, depth, across, left, len(px))
            prepared += 2 + divide_ticks(tops, area)    # a second round of divisions
            self._prepare_free = divided + 8
            if colour.see_through:
                paint &= dots != 0
            colour = self.pictures.colours[colour.number][dots]
        else:
            colour = np.broadcast_to(colour, (*near.shape, 3))
        self.depth[spot][paint] = near[paint]
        self.colour[spot][paint] = to_565(colour[paint] * light[paint][:, None] // 255)
        self.painted += int(paint.sum())
        self._count(inside, left, prepared, edges)

    def _look_up(self, glued, depth, across, left, width):
        """Which dot of its picture belongs at each pixel.

        Far away, one pixel covers more of the picture than nearby, so the place on the
        picture does not change evenly. But place x depth and depth itself do (depth is
        1 / distance). So the exact place needs a division: it is done at both ends of
        each group of pixels, and in between it changes in even steps. More than 8 pixels
        would be too coarse, so then there are several such groups."""
        size = min(self.painters, 8)
        groups = np.arange(left // size, (left + width - 1) // size + 1) * size - left
        ends = np.stack([groups, groups + size])                    # pixels, from "left"
        far = [np.clip(across(depth, e), 1, DEPTH_TOP) for e in ends]
        lanes = (np.arange(width) + left) % size
        group = (np.arange(width) + left) // size - left // size
        places = []
        for i in (0, 1):
            times = np.array([edge(p[i]) for p in glued.places]) * depth >> 6
            q = []
            for e, d in zip(ends, far):
                # The ends can be outside the triangle, so also a little outside the picture.
                # Adding 4 keeps the number positive: 3 bits, 6 bits of dot, 6 finer bits.
                t = np.maximum(across(times, e) + 4 * d, 0)
                q.append(np.where(t >= 8 * d, 32767, (t << 12) // d))
            place = q[0][:, group] + ((q[1] - q[0])[:, group] * lanes // size) - 4 * 4096
            places.append(np.clip(place, 0, 4095) >> 6)
        return self.pictures.dots[glued.number][places[1], places[0]]

    def _count(self, inside, left, prepared, edges):
        """Count the ticks for a triangle. The painters go through each row in groups of
        pixels. edges: for each edge its value at the start of every row, and how much
        that changes per group. A rising edge that is still negative HOP groups further on
        lets them hop there. A falling one that is negative in the next group ends the row."""
        first = left // self.painters
        starts = np.arange(first * self.painters, left + inside.shape[1], self.painters) - left
        groups = np.logical_or.reduceat(inside, np.maximum(starts, 0), axis=1)
        last, rows = groups.shape[1] - 1, np.arange(len(groups))
        x, spent = np.zeros(len(rows), dtype=np.int64), np.zeros(len(rows), dtype=np.int64)
        seen = np.full(len(rows), -1)           # when each row met its last pixels
        going = np.ones(len(rows), dtype=bool)
        while going.any():
            seen = np.where(going & groups[rows, x], spent, seen)
            spent += going
            hop, done = np.zeros(len(rows), dtype=bool), x == last
            for start, step in edges:
                if step > 0:
                    hop |= start + (x + HOP) * step < 0
                else:
                    done |= start + (x + 1) * step < 0
            going &= ~done & ~(hop & (x + HOP > last))
            x = np.where(going, x + np.where(hop, HOP, 1), x)
        begin = max(prepared, self._paint_free)
        self._finish_free = begin
        self._paint_free = begin + 1 + int(spent.sum())
        used = np.flatnonzero(seen >= 0)
        if len(used):  # the last pixels take a moment to be saved
            row = used[-1]
            saved = begin + 4 + int(spent[:row].sum() + seen[row])
            self._paint_free = max(self._paint_free, saved)
            self._saved = saved + LATE

    # ---- The result ----

    def picture(self):
        """The finished picture as red, green and blue, 0 to 255."""
        return to_rgb(self.colour)

    @property
    def memory_kb(self):
        return self.width * self.height * 4 / 1024  # 2 bytes of colour, 2 of depth


def wrap(number):
    """Keep 32 bits, like the hardware."""
    return (number + (1 << 31) & 0xFFFFFFFF) - (1 << 31)


def divide_ticks(tops, area):
    """How long the hardware divides, at 3 bits of the answer per tick. It looks if the
    answers fit in 21 or 27 bits. If not, it works out all 51."""
    biggest = max(~t if t < 0 else t for t in tops) << 16
    return next(bits for bits in (21, 27, 51) if bits == 51 or biggest >> bits < area) // 3


def to_rgb(colour):
    """Unpack 16-bit colours into red, green and blue, 0 to 255."""
    r, g, b = colour >> 11, colour >> 5 & 63, colour & 31
    return np.stack([r << 3 | r >> 2, g << 2 | g >> 4, b << 3 | b >> 2], axis=2).astype(np.uint8)


def to_565(rgb):
    """Pack red, green and blue into 16 bits, as small screens do."""
    rgb = np.asarray(rgb, dtype=np.int64)
    return rgb[..., 0] >> 3 << 11 | rgb[..., 1] >> 2 << 5 | rgb[..., 2] >> 3
