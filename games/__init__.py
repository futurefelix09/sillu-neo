"""Games for Sillu Neo. A game is one file in Pocket Python, plus its shapes and pictures.

    from games import GAMES
    game = GAMES["run"]()
    game.film(keys)         run the real circuits, and get every picture
    game.in_python(keys)    the same in normal Python, to compare
"""
import math
from pathlib import Path

import numpy as np

from chip.engine import for_fast_engine
from graphics.gpu import SUB, Gpu
from graphics.pictures import Glued, Pictures, crate, edge, letter_place, letters, road, shades
from graphics.shapes import (BLUE, GREEN, PURPLE, RED, WHITE, YELLOW, _shape, ball, cube, floor,
                             glued_box, ring, whole)
from hardware.graphics import CLEAR, DRAW, FLAT, SHORT, rgb, shape_words
from hardware.loader import GRAPHICS, LOADER_WORDS, COMMANDS, WEIGHTS, flash_contents, loader_memory, picture_pieces
from hardware.pocket import in_python, translate
from hardware.soc_t2 import T2Board
from hardware.sound import NOISE, SAW, TRIANGLE, note

HERE = Path(__file__).parent
OWN_WORDS, GRAPHICS_WORDS = 2048, 4096
LIST_WORDS = 1472                   # room for the drawing commands of one picture
SHAPES_AT = 2 * LIST_WORDS          # first two lists that take turns, then the shapes
SINE = [round(16384 * math.sin(2 * math.pi * i / 256)) for i in range(256)]
# The tune of SILLU RUN, in vibrations per second (0 = a pause).
TUNE = (523, 659, 784, 659, 880, 784, 659, 0, 587, 698, 880, 698, 784, 659, 587, 0)
BASS = (131, 175, 147, 196)
NOTHING = 0x13                      # an instruction that does nothing
LETTERS = 2                         # which picture has the letters


def _signed(n):
    return (int(n) + (1 << 31) & 0xFFFFFFFF) - (1 << 31)


class _Speaker:
    """The sound part for the Python version. It only remembers the notes."""

    def __init__(self, notes, pictures):
        self.notes, self.pictures = notes, pictures

    def __setitem__(self, voice, note):
        if not 0 <= voice < 4 or not -1 << 31 <= note < 1 << 31:
            raise IndexError(f"{note} at {voice}")
        self.notes.append((self.pictures[0], voice, note))


class _Memory:
    """A piece of the chip's memory for the Python version."""

    closed = range(0)               # the chip is still reading this part
    end = 1 << 30                   # the program may only write before this

    def __init__(self, words, size):
        self.words = np.zeros(size, dtype=np.int64)
        self.words[:len(words)] = [_signed(w) for w in words]

    def __getitem__(self, i):
        if i < 0:
            raise IndexError(i)
        return int(self.words[i])

    def __setitem__(self, i, value):
        if not 0 <= i < self.end or i in self.closed or not -1 << 31 <= value < 1 << 32:
            raise IndexError(f"{value} at {i}")
        self.words[i] = _signed(value)


class _NoMoreKeys(Exception):
    pass


def _folder(name, size, chip):
    """Each size has its own files, because two of them may be running at the same time."""
    return (f"game_{name}" + "_full" * (chip.get("together") == 16)
            + "_{}x{}".format(*size) * (tuple(size) not in ((320, 240), (800, 600))))


class Game(T2Board):
    """shapes: {name: shape}. texts: {name: text}. numbers and lists: more names that the
    game uses. model: for the AI engine."""

    title = "Sillu Neo"

    def __init__(self, name, shapes, texts, numbers=None, lists=None, pictures=(), model=None, painters=8,
                 size=(320, 240), **chip):
        self.model, self.pictures = model, Pictures(pictures)
        words, table, names = [0] * SHAPES_AT, [], {"DOT": size[0] // 10, "LIST_WORDS": LIST_WORDS, **(numbers or {})}
        for number, (shape_name, shape) in enumerate(shapes.items()):
            names[f"SHAPE_{shape_name}"] = number
            start = len(words)
            shape = whole(shape)
            more, middle = shape_words(shape, start)
            words += more
            table += [start, len(shape[0]), middle, len(shape[2])]
        text = []
        for text_name, letters_ in texts.items():
            names[f"TEXT_{text_name}"] = len(text)
            text += [99 if c == " " else letter_place(c) for c in letters_] + [-1]
        names["LETTER_PICTURE"] = _signed(1 << 31 | 1 << 26 | LETTERS << 24)
        lists = {"SHAPES": table, "SINE": SINE, "TEXTS": text, **(lists or {})}
        self.text = (HERE / "library.py").read_text() + "\n\n" + (HERE / f"{name}.py").read_text()
        self.names, self.lists, self.start_words = names, lists, words
        # Room for the loader stays free, so the same program runs on the console.
        room = chip.get("own_words", OWN_WORDS) - LOADER_WORDS
        self.program, self.translation = translate(self.text, names, lists, room, loader_at=room)
        program = [NOTHING, *self.program[1:]]
        super().__init__(_folder(name, size, chip), program, words, model, self.pictures, size=size, painters=painters,
                         **{"own_words": OWN_WORDS, "graphics_words": GRAPHICS_WORDS, **chip})

    def film(self, keys, fast=True):
        """Play with these keys, one number per picture. Returns (pictures as (depth,
        colour), ticks to draw each, ticks until the game was ready for the next keys)."""
        said, drawn, seen = self.talk(keys, 1, 1, fast)
        if any(a != "." for a, _ in said):
            raise RuntimeError("the game stopped")
        return seen, drawn, [t for _, t in said]

    def in_python(self, keys, draw=True):
        """The same in normal Python. keys: numbers, or a function that gets the game's
        names and returns the next key. Returns (list of Gpu, the game's names)."""
        graphics = _Memory(self.start_words, GRAPHICS_WORDS)
        graphics.end = SHAPES_AT        # a list that is too long must not reach the shapes
        ai = _Memory(self.model.machine.data.view("<i4") if self.model else [], self.memory_bytes // 4)
        gpus, more = [], iter(keys) if not callable(keys) else None
        self.notes = []                 # (picture, voice, note)

        pictures = [-1]

        def receive():
            key = next(more, None) if more else keys(space)
            if key is None:
                raise _NoMoreKeys
            pictures[0] += 1
            return key

        def start_ai():
            count = self.model.sizes[0]
            inputs = ai.words[:count // 4].astype("<i4").view(np.int8)[None]
            scores = self.model.run(inputs)[0][0]
            place = self.model.places[-1] // 4
            ai.words[place:place + len(scores)] = scores

        def start_drawing(at):
            graphics.closed = range(at, at + LIST_WORDS)
            if draw:
                gpus.append(self.python_drawing(graphics.words.tolist(), at))

        space = in_python(self.text, {
            **self.names, **self.lists, "GRAPHICS": graphics, "AI": ai, "SOUND": _Speaker(self.notes, pictures), "receive": receive,
            "send": lambda n: None, "start_ai": start_ai, "wait_for_ai": lambda: 1,
            "start_drawing": start_drawing, "wait_for_drawing": lambda: 1, "lost_byte": lambda: 0})
        try:
            space["main"]()
        except _NoMoreKeys:
            pass
        return gpus, space

    def pieces(self):
        """This game for the loader: every memory and what goes into it."""
        used = len(self.translation.values) + self.translation.instructions
        model = self.model and for_fast_engine(self.model, self.together)
        return [(0, self.program[:used]), (GRAPHICS + 4 * SHAPES_AT, self.start_words[SHAPES_AT:]),
                *([(COMMANDS, model.program), (WEIGHTS, model.machine.weights.view("<u4").tolist())] if model else []),
                *picture_pieces(self.pictures)]

    def python_drawing(self, words, at=0):
        """Draw the list of commands at this place with the Python graphics."""
        def low(w):
            return (w + 32768 & 0xFFFF) - 32768

        def paint(w):
            if not w >> 31 & 1:
                return w >> 16 & 255, w >> 8 & 255, w & 255
            return Glued(w >> 24 & 3, [(w >> s & 15, w >> s + 4 & 15) for s in (0, 8, 16)], bool(w >> 26 & 1))
        gpu = Gpu(*self.size, self.painters, self.pictures)
        while words[at] & 3:
            kind, short = words[at] & 3, words[at] & SHORT
            if kind == CLEAR:
                row, colours = words[at] >> 16, [paint(w & 0xFFFFFF) for w in words[at + 1:at + 3]]
                if short or row and words[at + 3] != row << 16 | SHORT | CLEAR:
                    raise ValueError("a sky that ends at a row needs the ground from there, and nothing else does")
                if row:
                    colours.append((row, *(paint(w & 0xFFFFFF) for w in words[at + 4:at + 6])))
                    at += 3
                gpu.clear(*colours)
                at += 3
            elif kind == DRAW:
                corner, corners, triangle, triangles = words[at + 1:at + 5]
                numbers = np.array([(low(w), w >> 16) for w in words[corner:corner + 3 * corners]]).reshape(-1, 6)
                pairs = [words[triangle + 2 * i:triangle + 2 * i + 2] for i in range(triangles)]
                colours = [paint(w) for _, w in pairs]
                # In memory, corners two and three are swapped.
                colours = [c._replace(places=[c.places[i] for i in (0, 2, 1)]) if isinstance(c, Glued) else c
                           for c in colours]
                gpu.draw((numbers[:, :3], numbers[:, 3:],
                          np.array([(w & 511, w >> 18 & 511, w >> 9 & 511, (w >> 9 & 511) + (w >> 27 & 31)) for w, _ in pairs]), colours),
                         None if short else np.array(words[at + 5:at + 14]).reshape(3, 3),
                         [w / 4096 for w in words[at + (5 if short else 14):][:3]])
                at += 8 if short else 17
            elif short:
                gpu.sprite(low(words[at + 1]), low(words[at + 1] >> 16), low(words[at + 2] >> 16), words[at + 2] & 63,
                           words[at] >> 24 & 3, bool(words[at] >> 26 & 1))
                at += 3
            elif kind == FLAT:
                a, b, c, d, e, f, colour = (w & 0xFFFFFFFF for w in words[at + 1:at + 8])
                gpu.triangle(np.array([(low(w), low(w >> 16)) for w in (a, b, c)]),
                             np.array([d & 0xFFFF, d >> 16, e & 0xFFFF]),
                             np.array([e >> 16 & 255, e >> 24, f & 255]), paint(colour))
                at += 8
        return gpu


def tree():
    """A round tree. Colour 0 is see-through."""
    rng = np.random.default_rng(3)
    down, across = np.mgrid[0:64, 0:64] + 0.5
    dots = np.zeros((64, 64), dtype=int)
    dots[(abs(across - 32) < 4 + (down - 50) / 8) & (down > 38)] = 1
    for y, x, r in ((22, 32, 20), (30, 18, 13), (30, 46, 13), (13, 34, 12)):
        inside = (down - y) ** 2 + (across - x) ** 2 < r * r
        shade = 9 + ((across - x) * -0.18 + (down - y) * -0.22).astype(int) + rng.integers(-1, 2, (64, 64))
        dots[inside] = np.clip(shade, 2, 15)[inside]
    return dots, [(0, 0, 0), (110, 74, 44), *shades((18, 66, 34), (150, 222, 96), 14)]


def standing(wide, high, number, pieces=((0, 0, 15, 15),)):
    """A flat picture that stands on the ground and looks at us. pieces: only these parts of
    it, (left, top, right, bottom), so the painters do not visit places where nothing is.
    They are counted like the places of a glued picture: 4 dots each, and 15 is the edge."""
    corners, triangles, paint = [], [], []
    for left, top, right, bottom in pieces:
        first = len(corners)
        around = (left, bottom), (right, bottom), (right, top), (left, top)
        corners += [(wide * (edge(x) / 32 - 1), high * (1 - edge(y) / 64), 0) for x, y in around]
        for a, b in ((1, 2), (2, 3)):
            triangles.append((first, first + a, first + b))
            paint.append(Glued(number, (around[0], around[a], around[b]), True))
    return _shape(corners, [(0, 0.7, 0.7)] * len(corners), triangles, paint)


def half_road(top):
    """One of the two halves of the road picture, on 3 units of road."""
    corners, directions, triangles, _ = floor(3, 3, 1)
    low, high = (8, 0) if top else (15, 8)
    return corners, directions, triangles, [Glued(1, ((0, low), (15, low), (15, high))),
                                            Glued(1, ((0, low), (15, high), (0, high)))]


def upright(shape):
    """Turn a flat shape, so it stands."""
    corners, directions, triangles, colours = shape
    return (*(np.stack([a[:, 0], a[:, 2], -a[:, 1]], axis=1) for a in (corners, directions)), triangles, colours)


def seen_box(wide, high, deep, colour):
    """A plain box without its bottom and back."""
    corners, directions, triangles, _ = glued_box(wide, high, deep, 0, range(4))
    return corners, directions, triangles, [colour] * len(triangles)


class Run(Game):
    title = "SILLU RUN   (arrows, space = start, P = the AI plays, Esc = quit)"

    def __init__(self, model=None, **more):
        from . import pilot
        self.pilot = for_fast_engine(model or pilot.load(), more.get("together", 4))
        shapes = {"ROAD": half_road(False), "ROAD_2": half_road(True),
                  "TREE": standing(1.3, 3.2, 3, ((0, 0, 15, 11), (6, 11, 10, 15))), "TALL": glued_box(0.8, 0.8, 0.5, 0, range(4)),
                  "LOW": glued_box(0.8, 0.35, 0.35, 0, range(4)), "RING": upright(ring(0.42, 0.12, rows=5, columns=10)),
                  "BALL": ball(0.45, rows=7, columns=10)}
        super().__init__("run", shapes, {"PILOT": "AI PLAYS", "TITLE": "SILLU RUN", "START": "PRESS SPACE"},
                         {"GRASS": rgb((70, 111, 51)), "GRASS_NEAR": rgb((58, 91, 42)), "SKY_TOP": rgb((52, 120, 214)), "SKY_BOTTOM": rgb((236, 240, 246)),
                          "AI_ANSWERS": self.pilot.places[-1] // 4,
                          "SOUND_START": note(330, 40, 6, TRIANGLE, 4), "SOUND_JUMP": note(260, 45, 3, TRIANGLE, 15),
                          "SOUND_CRASH": note(9000, 60, 9, NOISE, -10), "SOUND_RING": note(1319, 30, 4, TRIANGLE, 1)},
                         {"TUNE": [note(p, 14, 5, TRIANGLE) if p else 0 for p in TUNE],
                          "BASS": [note(p, 26, 15, TRIANGLE) for p in BASS]},
                         (crate(), road(), letters(), tree()), self.pilot, **more)


class Bricks(Game):
    title = "SILLU BRICKS   (left, right, space = throw, Esc = quit)"

    def __init__(self, **more):
        shapes = {"WALL": glued_box(0.25, 0.7, 0.3, 0, range(4)), "CEILING": glued_box(0.7, 0.25, 0.3, 0, (0, 2, 3, 4)),
                  "BAT": glued_box(0.95, 0.2, 0.3, 0, range(4)), "BALL": ball(0.27, (WHITE, YELLOW), rows=6, columns=8)}
        for i, colour in enumerate((BLUE, GREEN, YELLOW, RED, PURPLE)):
            shapes["BRICK" if i == 0 else f"BRICK_{i}"] = seen_box(0.46, 0.21, 0.3, colour)
        super().__init__("bricks", shapes, {"TITLE": "SILLU BRICKS", "START": "PRESS SPACE"},
                         {"SPACE_TOP": rgb((10, 10, 32)), "SPACE_BOTTOM": rgb((58, 34, 92)),
                          "SOUND_THROW": note(300, 40, 3, TRIANGLE, 12), "SOUND_BAT": note(220, 45, 2, TRIANGLE),
                          "SOUND_BRICK": note(700, 26, 2), "SOUND_LOST": note(500, 40, 9, SAW, -6),
                          "SOUND_WON": note(400, 45, 12, TRIANGLE, 5)}, None,
                         (crate(), road(), letters()), **more)


GAMES = {"run": Run, "bricks": Bricks}


class Console(T2Board):
    """Sillu Neo with only the loader inside. The games come from a flash chip: the first byte
    chooses one (1 = SILLU RUN, 2 = SILLU BRICKS), and all other bytes are keys."""

    def __init__(self, size=(320, 240), games=None, **chip):
        self.games = games or {1: Run(size=size, **chip), 2: Bricks(size=size, **chip)}
        self.flash = flash_contents({number: game.pieces() for number, game in self.games.items()})
        super().__init__(_folder("console", size, chip), loader_memory(OWN_WORDS), [0], size=size,
                         **{"own_words": OWN_WORDS, "graphics_words": GRAPHICS_WORDS, "memory_bytes": 1024,
                            "weight_bytes": 8192, **chip})
