"""Stores the weights of an AI model in half the space: 4 bits each instead of 8.

Each layer gets its own list of 16 weights. The list is chosen so that every weight of the
layer has a very similar one in it. Then 4 bits per weight are enough: they say which one of
the 16 it is. A small circuit in the AI engine looks it up, so the multipliers still get
normal 8-bit weights.

    small = half_size(model)            another model, only a little less exact
    for_fast_engine(small)              sees that 16 weights are enough, and packs them
"""
import copy

import numpy as np

VALUES = 16


def similar(weights):
    """The same layer with at most 16 different weights, each as near as possible."""
    values, count = np.unique(weights, return_counts=True)
    if len(values) <= VALUES:
        return weights
    chosen = np.quantile(weights, (np.arange(VALUES) + 0.5) / VALUES)
    for _ in range(100):        # each weight joins the nearest, which moves to the middle of its group
        group = np.abs(values[:, None] - chosen).argmin(axis=1)
        size = np.bincount(group, count, VALUES)
        middle = np.bincount(group, count * values, VALUES) / np.maximum(size, 1)
        chosen = np.where(size > 0, middle, chosen)
    chosen = np.unique(np.rint(chosen)).astype(np.int16)
    nearest = chosen[np.abs(values[:, None].astype(np.int16) - chosen).argmin(axis=1)]
    return nearest[np.searchsorted(values, weights)].astype(np.int8)


def half_size(model):
    """model: from compile_model(..., one_at_a_time=True), or an ImageModel."""
    small = copy.copy(model)
    small.layers = [(similar(w), b, shift) for w, b, shift in model.layers]
    small._write_program()
    return small


def pack(weights, together):
    """weights: inputs x answers of one group, at most 16 different ones in the layer, as
    numbers from 0 to 15. Returns rows of 4 x together bytes. Each row has the weights of 8
    inputs: every lane has a quarter of it, first for one word of inputs, then for the next."""
    rows = np.pad(weights, ((0, -len(weights) % 8), (0, 0))).reshape(-1, 2, 4, together)
    small = rows.transpose(0, 2, 1, 3).reshape(-1, 2).astype(np.uint8)
    return small[:, 0] | small[:, 1] << 4
