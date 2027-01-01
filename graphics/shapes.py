"""Shapes made of triangles. Each is (corners, directions, triangles, colours).

corners:    where each corner is
directions: which way the surface faces there, for the light
triangles:  three corner numbers each, anticlockwise when seen from outside. Or four each:
            see "whole"
"""
import numpy as np

from .gpu import ONE, TURN
from .pictures import Glued, edge

RED, GREEN, BLUE = (240, 70, 60), (70, 210, 110), (70, 130, 250)
LIGHT_OFF = 0.25    # how wrong the light may be in one corner of a side, compared to full light
YELLOW, PURPLE, WHITE = (250, 205, 60), (180, 90, 235), (240, 240, 245)


def _shape(corners, directions, triangles, colours):
    return (np.rint(np.array(corners) * ONE).astype(np.int64),
            np.rint(np.array(directions) * TURN).astype(np.int64),
            np.array(triangles), colours)


def _fits(corners, directions, a, b, c, d):
    """Can the painters guess corner d from the other three? They know how things change
    along a flat side. The place must be right, and the light nearly."""
    here, light = corners[[b, c, d]] - corners[a], directions[[b, c, d]] - directions[a]
    share = np.linalg.lstsq(here[:2].T.astype(float), here[2], rcond=None)[0]
    return abs(share @ here[:2] - here[2]).max() < 3 and abs(share @ light[:2] - light[2]).max() < LIGHT_OFF * TURN


def whole(shape):
    """Join each two triangles that make one flat side with four corners. The painters can
    do such a side in one go, and that is quicker. Triangles that do not fit stay alone:
    then the fourth corner is the third again. Those without any size disappear."""
    corners, directions, triangles, colours = shape
    size = np.cross(corners[triangles[:, 1]] - corners[triangles[:, 0]], corners[triangles[:, 2]] - corners[triangles[:, 0]])
    left = [(tuple(t), c) for t, c, some in zip(triangles.tolist(), colours, abs(size).max(axis=1) > 0) if some]
    joined, paint = [], []
    while left:
        (a, b, c), colour = left.pop(0)
        side = a, b, c, c
        if left and left[0][0][:2] == (a, c):
            d, other = left[0][0][2], left[0][1]
            glued = isinstance(colour, Glued)
            if glued and isinstance(other, Glued):
                pa, pb, pc, pd = (np.array([edge(p) for p in place]) for place in (*colour.places, other.places[2]))
                same = (pa + pc == pb + pd).all() and other.places[:2] == (colour.places[0], colour.places[2])
                same = same and (other.number, other.see_through) == (colour.number, colour.see_through)
            else:
                same = not isinstance(other, Glued) and not glued and tuple(colour) == tuple(other)
            # The fourth corner must come soon after the third. Without a picture, any corner can be first.
            for turn in range(1 if glued else 4) if same else ():
                some = [(a, b, c, d)[(i + turn) % 4] for i in range(4)]
                if 0 < some[3] - some[2] < 32 and _fits(corners, directions, *some):
                    side = some
                    left.pop(0)
                    break
        joined.append(side)
        paint.append(colour)
    return corners, directions, np.array(joined), paint


def cube(size=1.0, colours=(RED, GREEN, BLUE, YELLOW, PURPLE, WHITE)):
    """Six sides with two triangles each. size: from the middle to a side."""
    corners, directions, triangles, paint = [], [], [], []
    for side in range(6):
        out = np.zeros(3)
        out[side % 3] = 1 if side < 3 else -1
        u = np.roll(np.abs(out), 1)
        v = np.cross(out, u)
        first = len(corners)
        corners += [size * (out + a * u + b * v) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        directions += [out] * 4
        triangles += [(first, first + 1, first + 2), (first, first + 2, first + 3)]
        paint += [colours[side]] * 2
    return _shape(corners, directions, triangles, paint)


def glued_box(wide, high, deep, number, sides=range(6)):
    """A box with a picture glued onto each side. Leave out sides that nobody can see:
    0 right, 1 top, 2 front, 3 left, 4 bottom, 5 back."""
    corners, directions, triangles, _ = cube()
    keep = [t for s in sides for t in (2 * s, 2 * s + 1)]
    used = sorted({c for t in keep for c in triangles[t]})
    size = np.array([wide, high, deep])
    # For each side: which direction is left, and which is up, when we look straight at it.
    left = {0: (0, 0, 1), 1: (-1, 0, 0), 2: (-1, 0, 0), 3: (0, 0, -1), 4: (-1, 0, 0), 5: (1, 0, 0)}
    up = {1: (0, 0, -1), 4: (0, 0, 1)}

    def place(side, corner):
        return tuple(0 if corners[corner] @ way > 0 else 15 for way in (left[side], up.get(side, (0, 1, 0))))
    paint = [Glued(number, tuple(place(t // 2, c) for c in triangles[t])) for t in keep]
    return (np.rint(corners[used] * size).astype(np.int64), directions[used],
            np.array([[used.index(c) for c in triangles[t]] for t in keep]), paint)


def floor(wide, deep, number):
    """A flat piece of ground with a picture on it. Its near edge is at 0."""
    corners = [(-wide, 0, 0), (wide, 0, 0), (wide, 0, -deep), (-wide, 0, -deep)]
    return _shape(corners, [(0, 1, 0)] * 4, [(0, 1, 2), (0, 2, 3)],
                  [Glued(number, ((0, 15), (15, 15), (15, 0))), Glued(number, ((0, 15), (15, 0), (0, 0)))])


def _wrap(point, rows, columns, colours):
    """Cover a round shape with squares. point(row, column) gives (corner, direction)."""
    corners, directions = zip(*(point(r / rows, c / columns)
                                for r in range(rows + 1) for c in range(columns + 1)))
    triangles, paint = [], []
    for r in range(rows):
        for c in range(columns):
            a = r * (columns + 1) + c
            b, d, e = a + 1, a + columns + 1, a + columns + 2
            triangles += [(a, d, e), (a, e, b)]
            paint += [colours[(r + c) % len(colours)]] * 2
    return _shape(corners, directions, triangles, paint)


def ball(size=1.0, colours=(WHITE, RED), rows=10, columns=16):
    def point(r, c):
        down, around = np.pi * r, 2 * np.pi * c
        out = np.array([np.sin(down) * np.sin(around), np.cos(down), np.sin(down) * np.cos(around)])
        return size * out, out
    return _wrap(point, rows, columns, colours)


def ring(size=1.0, thick=0.3, colours=(YELLOW,), rows=12, columns=28):
    def point(r, c):
        tube, around = -2 * np.pi * r, 2 * np.pi * c
        middle = np.array([np.sin(around), 0, np.cos(around)])
        out = np.cos(tube) * middle + np.array([0, np.sin(tube), 0])
        return size * middle + thick * out, out
    return _wrap(point, rows, columns, colours)
