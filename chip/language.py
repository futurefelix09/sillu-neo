"""Runs a small Llama-style language model on the chip.

The chip writes as many stories at once as the grid has rows. They all share
the same weights, so each weight is fetched once and used for every story.
"""
from dataclasses import dataclass

import numpy as np

from .machine import Machine
from .program import assemble
from .small import pack, packed_size
from .vector import best_bytes, packed_bytes, read_best


@dataclass
class LanguageModel:
    """A trained model, in normal 32-bit decimals.

    layers: one dictionary per layer. wq, wk, wv, wo, w1, w2 and w3 have one row
    per output; norm1 and norm2 have one number per column.
    """
    words: np.ndarray  # one row of numbers for each word piece
    layers: list
    norm: np.ndarray
    heads: int
    max_words: int


def turning_table(head, max_words):
    """cos and sin for every position, side by side."""
    speed = 1 / 10000 ** (np.arange(0, head, 2) / head)
    angle = np.arange(max_words)[:, None] * speed
    return np.stack([np.cos(angle), np.sin(angle)], axis=2).reshape(
        max_words, head).astype(np.float32)


def normal_scores(model, tokens, last_only=False):
    """Scores from a normal computer, for whole stories (stories x words).

    Written separately from the chip's method, to check the chip against it.
    """
    def norm(x, gain):
        return x / np.sqrt((x * x).mean(axis=-1, keepdims=True) + 1e-5) * gain

    stories, words = tokens.shape
    dim = model.words.shape[1]
    head = dim // model.heads
    table = turning_table(head, words)
    turn = (table[:, 0::2] + 1j * table[:, 1::2]).astype(np.complex64)
    future = np.triu(np.full((words, words), -np.inf, dtype=np.float32), 1)

    def split(x):
        return x.reshape(stories, words, model.heads, head).transpose(0, 2, 1, 3)

    def rotate(x):
        x = split(x)
        pair = (x[..., 0::2] + 1j * x[..., 1::2]) * turn
        return np.stack([pair.real, pair.imag], axis=-1).reshape(x.shape)

    x = model.words[tokens]
    for layer in model.layers:
        y = norm(x, layer["norm1"])
        q, k = rotate(y @ layer["wq"].T), rotate(y @ layer["wk"].T)
        match = q @ k.transpose(0, 1, 3, 2) / head**0.5 + future
        share = np.exp(match - match.max(axis=-1, keepdims=True))
        share /= share.sum(axis=-1, keepdims=True)
        mixed = (share @ split(y @ layer["wv"].T)).transpose(0, 2, 1, 3)
        x = x + mixed.reshape(stories, words, dim) @ layer["wo"].T
        y = norm(x, layer["norm2"])
        a = y @ layer["w1"].T
        x = x + (a / (1 + np.exp(-a)) * (y @ layer["w3"].T)) @ layer["w2"].T
    if last_only:
        x = x[:, -1:]
    return norm(x, model.norm) @ model.words.T


class StoryChip:
    """The chip, loaded with a language model and its program.

    grid_size:   calculators per side, and how many stories it writes at once
    small_words: store the big table of words with 4 bits per number, not 8
    best_only:   keep only the most likely next words, not every score
    """

    def __init__(self, model, grid_size=16, fast=True, outside_bytes_per_tick=16,
                 small_words=True, best_only=True):
        n = self.n = grid_size
        self.model = model
        dim = self.dim = model.words.shape[1]
        hidden = model.layers[0]["w1"].shape[0]
        vocab = self.vocab = len(model.words)
        for size in (dim, hidden, vocab):
            if size % n:
                raise ValueError(f"model sizes must be multiples of {n}")

        # On the chip: only what is being worked on right now.
        position = 0

        def reserve(size):
            nonlocal position
            place = position
            position += -(-size // 4) * 4
            return place

        row = 4 * n * dim
        self.x = reserve(row)
        temp, q, k, v = (reserve(row) for _ in range(4))
        wide1, wide2 = reserve(4 * n * hidden), reserve(4 * n * hidden)
        self.block = reserve(packed_bytes(n, max(dim, hidden)))
        self.best_only = best_only
        if best_only:
            self.best, group = reserve(best_bytes(n)), reserve(4 * n * n)
        self.on_chip_bytes = position

        # Outside: weights, tables, and what the chip remembers of each story.
        stored = []

        def store(array):
            place = reserve(array.nbytes)
            stored.append((place, array))
            return place

        def store_weights(weights):
            """8 bits per weight, with one scale for each output."""
            scale = np.abs(weights).max(axis=1) / np.float32(127)
            scale[scale == 0] = 1
            small = np.rint(weights / scale[:, None]).astype(np.int8)
            # Arrange them in the order the grid reads them.
            tiles = small.reshape(-1, n, weights.shape[1]).transpose(0, 2, 1)
            return "STREAM", store(np.ascontiguousarray(tiles)), store(scale), scale

        def store_small_weights(weights):
            packed, scale = pack(weights, n)
            return "STREAM4", store(packed), store(scale), scale

        table = store(turning_table(dim // model.heads, model.max_words))
        memory_size = model.max_words * packed_bytes(n, dim)
        self.text = [f"SET r5, {model.heads}"]
        self.labels = 0

        for i, layer in enumerate(model.layers, 1):
            keys, values = reserve(memory_size), reserve(memory_size)
            w = {name: store_weights(layer[name])
                 for name in ("wq", "wk", "wv", "wo", "w1", "w2", "w3")}
            self.text.append(f"# Layer {i}: look back at earlier words")
            self._vec("NORM", dim, r1=self.x, r2=store(layer["norm1"]), r3=temp)
            self._vec("PACK", dim, r1=temp, r3=self.block)
            for name, out in (("wq", q), ("wk", k), ("wv", v)):
                self._multiply(w[name], dim, dim, out)
            self._vec("ROTATE", dim, r2=table, r3=q)
            self._vec("ROTATE", dim, r2=table, r3=k)
            self._vec("KEEP", dim, r1=k, r3=keys)
            self._vec("KEEP", dim, r1=v, r3=values)
            self._vec("ATTEND", dim, r1=q, r2=keys, r4=values, r3=temp)
            self._vec("PACK", dim, r1=temp, r3=self.block)
            self._multiply(w["wo"], dim, dim, temp)
            self._vec("PLUS", dim, r1=temp, r3=self.x)
            self.text.append(f"# Layer {i}: think about each word")
            self._vec("NORM", dim, r1=self.x, r2=store(layer["norm2"]), r3=temp)
            self._vec("PACK", dim, r1=temp, r3=self.block)
            self._multiply(w["w1"], dim, hidden, wide1)
            self._multiply(w["w3"], dim, hidden, wide2)
            self._vec("GATE", hidden, r1=wide1, r2=wide2, r3=wide1)
            self._vec("PACK", hidden, r1=wide1, r3=self.block)
            self._multiply(w["w2"], hidden, dim, temp)
            self._vec("PLUS", dim, r1=temp, r3=self.x)

        self.text.append("# Score every possible next word")
        self._vec("NORM", dim, r1=self.x, r2=store(model.norm), r3=temp)
        self._vec("PACK", dim, r1=temp, r3=self.block)
        words = (store_small_weights if small_words else store_weights)(model.words)
        self.word_scale = words[3]
        if best_only:
            self._multiply_best(words, dim, vocab, group)
        else:
            self.scores = reserve(4 * n * vocab)
            self._multiply(words, dim, vocab, self.scores, unpack=False)
        self.text = "\n".join(self.text + ["STOP"])

        self.memory_bytes = position
        self.program = assemble(self.text)
        self.machine = Machine(n, bytes_per_tick=8 * n, memory_bytes=position,
                               fast=fast, on_chip_bytes=self.on_chip_bytes,
                               outside_bytes_per_tick=outside_bytes_per_tick)
        for place, array in stored:
            self.machine.write(place, array)

    def _set(self, **registers):
        """Set registers. One command holds up to 8,388,607, so big addresses
        need more than one."""
        for name, value in registers.items():
            part = min(value, 2**23 - 1)
            self.text.append(f"SET {name}, {part}")
            while value := value - part:
                part = min(value, 2**23 - 1)
                self.text.append(f"ADD {name}, {part}")

    def _vec(self, job, width, **registers):
        self._set(**registers)
        self.text.append(f"VEC {job}, {width}")

    def _multiply(self, weights, depth, cols, out, unpack=True):
        """Multiply the packed block by weights, one group of columns at a time."""
        n, (stream, place, scale, _) = self.n, weights
        size = packed_size(depth, n) if stream == "STREAM4" else depth * n
        self.labels += 1
        self._set(r1=self.block, r2=place, r3=out, r6=cols // n)
        self.text += [f"again{self.labels}:", f"{stream} {depth}", f"ADD r2, {size}",
                      f"SAVE r3, {cols * 4}", f"ADD r3, {n * 4}",
                      f"LOOP r6, again{self.labels}"]
        if unpack:
            self._vec("UNPACK", cols, r3=out, r2=scale, r4=self.block + n * depth)

    def _multiply_best(self, weights, depth, cols, group):
        """Score every word, one group at a time, keeping only the best."""
        n, (stream, place, scale, _) = self.n, weights
        size = packed_size(depth, n) if stream == "STREAM4" else depth * n
        self._vec("CLEAR", n, r1=self.best)
        self._set(r3=group, r4=self.block + n * depth, r6=cols // n)
        self._set(r0=place, r2=scale)
        self.text += ["again_best:", "SWAP r2", f"SET r1, {self.block}",
                      f"{stream} {depth}", f"ADD r2, {size}", f"SAVE r3, {4 * n}",
                      "SWAP r2", f"SET r1, {self.best}", f"VEC BEST, {n}",
                      f"ADD r2, {4 * n}", "LOOP r6, again_best"]

    def step(self, tokens, position):
        """Read one word piece per story. Returns (answer, Report).

        The answer is about the next word piece: (word numbers, scores) with
        the best first, or the scores of every word if best_only is off.
        """
        if not 0 <= position < self.model.max_words:
            raise ValueError(f"stories can have up to {self.model.max_words} pieces")
        self.machine.write(self.x, self.model.words[np.asarray(tokens)])
        report = self.machine.run(self.program, position=position)
        if self.best_only:
            return read_best(self.machine, self.best), report
        totals = self.machine.read(self.scores, (self.n, self.vocab))
        rows = self.machine.read(self.block + self.n * self.dim, (self.n,), np.float32)
        return totals.astype(np.float32) * self.word_scale * rows[:, None], report
