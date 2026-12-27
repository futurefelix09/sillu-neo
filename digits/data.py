"""Downloads (once) and reads the MNIST handwritten digits."""
import gzip
import hashlib
import urllib.request
from pathlib import Path

import numpy as np

FOLDER = Path(__file__).parent.parent / "data" / "mnist"
SOURCE = "https://storage.googleapis.com/cvdf-datasets/mnist/"
FILES = {  # name: (md5 fingerprint, bytes to skip at the start)
    "train-images-idx3-ubyte.gz": ("f68b3c2dcbeaaa9fbdd348bbdeb94873", 16),
    "train-labels-idx1-ubyte.gz": ("d53e105ee54ea40749a09fcbcd1e9432", 8),
    "t10k-images-idx3-ubyte.gz": ("9fb629c4189551a2d022fa330f9573f3", 16),
    "t10k-labels-idx1-ubyte.gz": ("ec29112dd5afa0611ce80d1b7f02629c", 8),
}


def _read(name):
    fingerprint, skip = FILES[name]
    path = FOLDER / name
    if path.exists():
        raw = path.read_bytes()
    else:
        print("Downloading", name)
        with urllib.request.urlopen(SOURCE + name, timeout=60) as reply:
            raw = reply.read()
    if hashlib.md5(raw).hexdigest() != fingerprint:
        raise ValueError(f"{name} is damaged or is not the expected file")
    if not path.exists():
        FOLDER.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    return np.frombuffer(gzip.decompress(raw), np.uint8, offset=skip)


def load(kind):
    """kind is "train" or "t10k". Returns (images 0..127, labels)."""
    images = _read(f"{kind}-images-idx3-ubyte.gz").reshape(-1, 28, 28)
    return (images >> 1).astype(np.int8), _read(f"{kind}-labels-idx1-ubyte.gz")


def crop(images, side):
    """Keep the middle side x side pixels, as one row of numbers per image."""
    edge = (28 - side) // 2
    middle = images[:, edge:edge + side, edge:edge + side]
    return middle.reshape(len(images), -1)


if __name__ == "__main__":
    for kind in ("train", "t10k"):
        images, labels = load(kind)
        print(kind, images.shape, "labels per digit:", np.bincount(labels))
