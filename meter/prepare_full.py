"""Cuts all 8 wheels out of every photo of the whole meter, once (about a minute).

    python -I meter/prepare_full.py

Photos: "badger model 55 water-meter drum digits dataset", Three, 2026, CC BY 4.0
https://huggingface.co/datasets/S3CUR/badger-55-watermeter
"""
import hashlib
import io
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
PROJECT = Path(__file__).resolve().parent.parent
sys.path += [str(PROJECT / "tools" / "pyarrow"), str(PROJECT)]

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from meter.find import cut_meter

SOURCE = PROJECT / "data" / "meter_full" / "captures.parquet"
RESULT = PROJECT / "data" / "meter_full" / "wheels.npz"
FINGERPRINT = "109f34021336f6d9a5ce0bb61c49e50d350f9e36a02ed289ceced13068f15bf0"
WHEELS, WHITE = 8, 4  # set once for this meter: the first 4 wheels are black on white


def cut(photo):
    windows, seen = cut_meter(Image.open(io.BytesIO(photo)).convert("L"), WHEELS, WHITE)
    return (np.zeros((WHEELS, 44, 28), np.uint8) if windows is None else windows), seen


if __name__ == "__main__":
    with SOURCE.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != FINGERPRINT:
            raise SystemExit("captures.parquet is damaged or is not the expected file")
    file = pq.ParquetFile(SOURCE)
    rest = file.read(columns=["captured_at", "digits", "sdr_floor_raw", "sdr_lookahead_raw"]).to_pydict()
    results = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        for batch in file.iter_batches(batch_size=150, columns=["image_bytes"]):
            results += pool.map(cut, batch.column(0).to_pylist(), chunksize=10)
    seen = np.array([s for _, s in results])
    np.savez_compressed(
        RESULT, windows=np.array([w for w, _ in results]), seen=seen,
        time=np.array(rest["captured_at"]), label=np.array(rest["digits"]),
        # The meter also sends its reading by radio, in steps of 100. The true
        # number at the time of the photo is between these two.
        radio_low=np.array(rest["sdr_floor_raw"]), radio_high=np.array(rest["sdr_lookahead_raw"]))
    print(f"{len(seen)} photos. Wheels seen: {dict(zip(*np.unique(seen, return_counts=True)))}")
    print("Saved to", RESULT)
