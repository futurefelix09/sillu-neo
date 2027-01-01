"""Pictures that are glued onto triangles ("textures"), such as a road or a wooden crate.

Each is 64x64 dots with 16 colours, so it needs only 2 KB. Dot colour 0 can be made
see-through, for text and round things.
"""
from collections import namedtuple

import numpy as np

SIDE = 64

# Used in place of a triangle's colour. places: for its three corners, where they are on
# the picture, (across, down) from 0 to 15. 15 means the far edge; the rest are 4 dots apart.
Glued = namedtuple("Glued", "number places see_through", defaults=(False,))


def edge(code):
    """Which dot a place from 0 to 15 stands for."""
    return SIDE if code == 15 else 4 * code


class Pictures:
    """A set of pictures for one chip: dots (number, down, across), colours (number, 16, 3)."""

    def __init__(self, pictures=(), room=4):
        if len(pictures) > room:
            raise ValueError(f"there is room for {room} pictures")
        self.dots = np.zeros((room, SIDE, SIDE), dtype=np.int64)
        self.colours = np.zeros((room, 16, 3), dtype=np.int64)
        for i, (dots, colours) in enumerate(pictures):
            dots, colours = np.asarray(dots), np.asarray(colours)
            if dots.shape != (SIDE, SIDE) or dots.min() < 0 or dots.max() > 15 or len(colours) > 16:
                raise ValueError("a picture has 64x64 dots and up to 16 colours")
            self.dots[i] = dots
            self.colours[i, :len(colours)] = colours


def shades(low, high, count):
    """Colours that go from one to another in even steps."""
    share = np.linspace(0, 1, count)[:, None]
    return np.rint(np.array(low) * (1 - share) + np.array(high) * share).astype(int).tolist()


def crate():
    """A wooden box with planks, a frame and nails."""
    rng = np.random.default_rng(1)
    down, across = np.mgrid[0:SIDE, 0:SIDE]
    grain = np.cumsum(rng.integers(-1, 2, (SIDE, SIDE)), axis=1)
    dots = 7 + np.clip(grain // 2, -2, 2) + (down // 11 % 2)
    dots[down % 11 == 0] = 2
    beam = np.abs(down - across) < 6
    dots[beam] = 10 + (grain[beam] > 0)
    dots[np.abs(np.abs(down - across) - 6) < 1] = 3
    frame = (down < 8) | (down > 55) | (across < 8) | (across > 55)
    dots[frame] = 11 + (grain[frame] > 1)
    dots[(down == 8) | (down == 55) | (across == 8) | (across == 55)] = 2
    dots[(down == 0) | (down == 63) | (across == 0) | (across == 63)] = 4
    for a in (3, 60):
        for b in (3, 60):
            dots[a - 1:a + 2, b - 1:b + 2] = 1
    return dots, shades((52, 28, 14), (246, 190, 116), 16)


def road():
    """Three lanes of road, seen from above. The far edge joins on to the near edge."""
    rng = np.random.default_rng(2)
    dots = rng.integers(2, 6, (SIDE, SIDE))
    down, across = np.mgrid[0:SIDE, 0:SIDE]
    dots[:, [0, 1, 62, 63]] = 15
    dots[:, [2, 61]] = 1
    dashes = down % 32 < 16
    for line in (21, 42):
        dots[:, line:line + 2][dashes[:, :2]] = 14
    return dots, shades((38, 40, 52), (92, 94, 112), 13) + [[255, 214, 90], [255, 236, 150], [250, 250, 255]]


def _letters():
    """Digits and letters on a 5x7 grid, one string of seven rows each."""
    text = """
0 01110 10001 10011 10101 11001 10001 01110
1 00100 01100 00100 00100 00100 00100 01110
2 01110 10001 00001 00110 01000 10000 11111
3 11110 00001 00001 01110 00001 00001 11110
4 00010 00110 01010 10010 11111 00010 00010
5 11111 10000 11110 00001 00001 10001 01110
6 00110 01000 10000 11110 10001 10001 01110
7 11111 00001 00010 00100 01000 01000 01000
8 01110 10001 10001 01110 10001 10001 01110
9 01110 10001 10001 01111 00001 00010 01100
A 01110 10001 10001 11111 10001 10001 10001
B 11110 10001 10001 11110 10001 10001 11110
C 01110 10001 10000 10000 10000 10001 01110
D 11110 10001 10001 10001 10001 10001 11110
E 11111 10000 10000 11110 10000 10000 11111
F 11111 10000 10000 11110 10000 10000 10000
G 01110 10001 10000 10111 10001 10001 01110
H 10001 10001 10001 11111 10001 10001 10001
I 01110 00100 00100 00100 00100 00100 01110
J 00111 00010 00010 00010 00010 10010 01100
K 10001 10010 10100 11000 10100 10010 10001
L 10000 10000 10000 10000 10000 10000 11111
M 10001 11011 10101 10101 10001 10001 10001
N 10001 11001 10101 10011 10001 10001 10001
O 01110 10001 10001 10001 10001 10001 01110
P 11110 10001 10001 11110 10000 10000 10000
Q 01110 10001 10001 10001 10101 10010 01101
R 11110 10001 10001 11110 10100 10010 10001
S 01111 10000 10000 01110 00001 00001 11110
T 11111 00100 00100 00100 00100 00100 00100
U 10001 10001 10001 10001 10001 10001 01110
V 10001 10001 10001 10001 10001 01010 00100
W 10001 10001 10001 10101 10101 11011 10001
X 10001 10001 01010 00100 01010 10001 10001
Y 10001 10001 01010 00100 00100 00100 00100
Z 11111 00001 00010 00100 01000 10000 11111
. 00000 00000 00000 00000 00000 01100 01100
! 00100 00100 00100 00100 00100 00000 00100
? 01110 10001 00001 00110 00100 00000 00100
- 00000 00000 00000 11111 00000 00000 00000
"""
    return {line[0]: [[int(c) for c in row] for row in line[2:].split()]
            for line in text.strip().splitlines()}


ORDER = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ.!?-"


def letters(colour=(255, 255, 255), shadow=(16, 18, 34)):
    """Every letter, 8x8 dots each, eight in a row, with a shadow so they are easy to read."""
    dots = np.zeros((SIDE, SIDE), dtype=int)
    for i, shape in enumerate(map(_letters().get, ORDER)):
        spot = dots[i // 8 * 8:i // 8 * 8 + 8, i % 8 * 8:i % 8 * 8 + 8]
        shape = np.array(shape)
        spot[1:8, 1:6][shape > 0] = 1
        spot[0:7, 0:5][shape > 0] = 2
    return dots, [(0, 0, 0), shadow, colour]


def letter_place(letter):
    """The number of a letter: its place on the picture is (number % 8, number // 8)."""
    return ORDER.index(letter)
