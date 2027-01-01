"""Downloads (once) and reads the tiny story model and its list of word pieces.

The model is "stories15M" by Andrej Karpathy, trained on the TinyStories data.
"""
import hashlib
import struct
import urllib.request
from pathlib import Path

import numpy as np

from chip.language import LanguageModel

GROUPS = Path(__file__).parent / "groups.npz"             # made by train_groups.py
FOLDER = Path(__file__).parent.parent / "data" / "stories"
FILES = {  # name: (where from, sha256 fingerprint)
    "stories15M.bin": (
        "https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin",
        "cd590644d963867a2b6e5a1107f51fad663c41d79c149fbecbbb1f95fa81f49a"),
    "tokenizer.bin": (
        "https://raw.githubusercontent.com/karpathy/llama2.c/master/tokenizer.bin",
        "50a52ef822ee9e83de5ce9d0be0a025a773d019437f58b5ff9dcafb063ece361"),
}
START, END = 1, 2  # special word pieces


def _read(name):
    source, fingerprint = FILES[name]
    path = FOLDER / name
    if path.exists():
        raw = path.read_bytes()
    else:
        print("Downloading", name)
        with urllib.request.urlopen(source, timeout=60) as reply:
            raw = reply.read()
    if hashlib.sha256(raw).hexdigest() != fingerprint:
        raise ValueError(f"{name} is damaged or is not the expected file")
    if not path.exists():
        FOLDER.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    return raw


def load_model():
    raw = _read("stories15M.bin")
    dim, hidden, layers, heads, key_heads, vocab, max_words = struct.unpack("7i", raw[:28])
    if key_heads != heads or vocab < 0:
        raise ValueError("this kind of model is not supported")
    numbers = np.frombuffer(raw, np.float32, offset=28)
    position = 0

    def take(*shape):
        nonlocal position
        size = int(np.prod(shape))
        position += size
        return numbers[position - size:position].reshape(shape)

    words = take(vocab, dim)
    parts = {  # the order they have in the file
        "norm1": take(layers, dim),
        "wq": take(layers, dim, dim), "wk": take(layers, dim, dim),
        "wv": take(layers, dim, dim), "wo": take(layers, dim, dim),
        "norm2": take(layers, dim),
        "w1": take(layers, hidden, dim), "w2": take(layers, dim, hidden),
        "w3": take(layers, hidden, dim),
    }
    norm = take(dim)
    return LanguageModel(words, [{k: v[i] for k, v in parts.items()}
                                 for i in range(layers)], norm, heads, max_words)


class WordPieces:
    """Turns text into word piece numbers and back."""

    def __init__(self, count=32000):
        raw = _read("tokenizer.bin")
        self.pieces, self.scores, position = [], [], 4
        for _ in range(count):
            score, length = struct.unpack_from("fi", raw, position)
            position += 8
            self.pieces.append(raw[position:position + length])
            self.scores.append(score)
            position += length
        self.numbers = {}
        for number, piece in enumerate(self.pieces):
            self.numbers.setdefault(piece, number)

    def encode(self, text):
        tokens = []
        for letter in " " + text.strip():
            raw = letter.encode()
            if raw in self.numbers:
                tokens.append(self.numbers[raw])
            else:  # unknown letters become raw bytes, stored from number 3
                tokens += [byte + 3 for byte in raw]
        while True:  # keep joining the best neighbouring pair
            best = None
            for i in range(len(tokens) - 1):
                number = self.numbers.get(self.pieces[tokens[i]] + self.pieces[tokens[i + 1]])
                if number is not None and (best is None or self.scores[number] > best[0]):
                    best = self.scores[number], i, number
            if best is None:
                return [START] + tokens
            tokens[best[1]:best[1] + 2] = [best[2]]

    def decode(self, tokens):
        raw = b"".join(bytes([t - 3]) if 3 <= t < 259 else self.pieces[t]
                       for t in tokens if t > END)
        return raw.decode(errors="replace").strip()
