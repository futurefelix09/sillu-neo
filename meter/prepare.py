"""Cuts the black digit window out of every meter photo, once.

    python -I meter/prepare.py

Photos: "badger model 55 water-meter drum digits dataset", Three, 2026, CC BY 4.0
https://huggingface.co/datasets/S3CUR/badger-55-watermeter
"""
import hashlib
import io
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path += [str(PROJECT / "tools" / "pyarrow"), str(PROJECT)]

import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from scipy.ndimage import label

from meter.find import cut_window, patch_box

SOURCE = PROJECT / "data" / "meter" / "slots.parquet"
RESULT = PROJECT / "data" / "meter" / "windows.npz"
FINGERPRINT = "cc66049ac19d35eba94ea16a119962a454d372a530932d676422e4ef64ec301a"


def find_window(grey):
    """The window is the dark patch around the middle, with a white digit on it.
    Returns left, top, right, bottom as parts of the picture (0 to 1), or None."""
    h, w = grey.shape
    middle = grey[h // 4:-h // 4, w // 3:-w // 3]
    dark = grey < (np.percentile(middle, 15) + np.percentile(grey, 85)) / 2
    patches, _ = label(dark)
    names = patches[h // 4:-h // 4, w // 3:-w // 3]
    if not names.any():
        return None
    rows, columns = np.nonzero(patches == np.bincount(names[names > 0]).argmax())
    return patch_box(rows, columns) / (w, h, w, h)


if __name__ == "__main__":
    raw = SOURCE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != FINGERPRINT:
        raise SystemExit("slots.parquet is damaged or is not the expected file")
    table = pq.read_table(io.BytesIO(raw)).to_pydict()
    pictures = [Image.open(io.BytesIO(b)).convert("L") for b in table["image_bytes"]]
    shapes = np.array([p.size[0] for p in pictures])
    boxes = [find_window(np.asarray(p, dtype=float)) for p in pictures]

    # A window far from the usual place for its wheel is a wrong guess (glare).
    slots, replaced = np.array(table["slot"]), 0
    for shape in np.unique(shapes):
        for slot in np.unique(slots):
            group = np.flatnonzero((shapes == shape) & (slots == slot))
            found = [boxes[i] for i in group if boxes[i] is not None]
            if not found:
                continue
            usual = np.median(found, axis=0)
            for i in group:
                if boxes[i] is None or abs(boxes[i] - usual).max() > 0.08:
                    boxes[i], replaced = usual, replaced + 1
            print(f"width {shape:>3}, wheel {slot}: {len(group):>5} photos, usual window",
                  usual.round(2))
    print(f"{replaced} of {len(boxes)} windows were not clear, so the usual place was used")

    windows = [cut_window(p, box * (p.size * 2)) for p, box in zip(pictures, boxes)]
    np.savez_compressed(
        RESULT, windows=np.array(windows),
        # 3.5 means half-way between 3 and 4. The photo owner's "digit" is not used:
        # it says 8 for a clear 9 whose wheel stopped a hair too early.
        position=np.array(table["theta_deg"], dtype=np.float32) / 36 % 10,
        slot=slots, fast_session=np.array(table["tier"]) == "platinum",
        day=np.array([t[:10] for t in table["captured_at"]]))
    print("Saved to", RESULT)
