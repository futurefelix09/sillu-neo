"""Stores weights in about half the space: 4 bits each instead of 8.

Weights are split into groups of 16. Each group has its own 8-bit multiplier:

    weight (8 bits) = small number (-8 to 7) x the group's multiplier

A small decoder on the chip does this as the weights arrive, so the grid still
works with normal 8-bit numbers.
"""
import numpy as np

GROUP = 16


def packed_size(depth, n):
    """Bytes for one grid-sized block of weights: depth rows of n numbers."""
    return depth * n // 2 + depth // GROUP * n


def pack(weights, n):
    """weights: decimals, one row per output.

    Returns (bytes in the order the grid reads them, scale of each output).
    """
    outputs, depth = weights.shape
    if outputs % n or depth % GROUP or n % 2:
        raise ValueError(f"4-bit weights need sizes that are multiples of {GROUP} and {n}")
    scale = np.abs(weights).max(axis=1) / np.float32(127)
    scale[scale == 0] = 1
    parts = []
    for start in range(0, outputs, max(n, 4096 // n * n)):  # in parts, to save memory
        piece = slice(start, start + max(n, 4096 // n * n))
        exact = (weights[piece] / scale[piece, None]).reshape(-1, depth // GROUP, GROUP)
        least = np.full(exact.shape[:2], np.inf, dtype=np.float32)
        small = np.zeros(exact.shape, dtype=np.int8)
        multiplier = np.ones(exact.shape[:2], dtype=np.int8)
        for size in range(1, 18):  # try every multiplier and keep the best
            for m in (size, -size):
                tried = np.clip(np.rint(exact / m), -8, 7)
                error = ((np.clip(tried * m, -128, 127) - exact) ** 2).sum(axis=2)
                better = error < least
                least[better] = error[better]
                small[better] = tried[better]
                multiplier[better] = m
        # Blocks of n outputs; in each, group after group: multipliers, numbers.
        blocks = len(exact) // n
        m = multiplier.reshape(blocks, n, -1).transpose(0, 2, 1).astype(np.uint8)
        x = small.reshape(blocks, n, -1, GROUP).transpose(0, 2, 3, 1)
        x = x.reshape(blocks, depth // GROUP, GROUP * n // 2, 2).view(np.uint8) & 15
        x = x[..., 0] | x[..., 1] << 4
        parts.append(np.concatenate([m, x], axis=2).reshape(-1))
    return np.concatenate(parts), scale


def unpack(raw, depth, n):
    """What the decoder does: bytes back to a block of 8-bit weights."""
    raw = raw.reshape(depth // GROUP, -1)
    multiplier = raw[:, :n].view(np.int8).astype(np.int16)
    pairs = raw[:, n:]
    small = np.empty(pairs.shape + (2,), dtype=np.int16)
    small[..., 0] = (pairs << 4).view(np.int8) >> 4  # keeps the minus sign
    small[..., 1] = pairs.view(np.int8) >> 4
    small = small.reshape(-1, GROUP, n)
    return np.clip(small * multiplier[:, None, :], -128, 127).astype(np.int8).reshape(depth, n)
