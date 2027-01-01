"""Trains small AI models with image layers (convolutions), using NumPy.

An image layer slides a small window over the picture, and looks for the same little
shapes everywhere: edges first, then corners and curves. So it needs fewer weights than
a normal layer and makes fewer mistakes.

A picture is height x width x channels. The first layer gets the picture folded: each
2x2 square of pixels becomes one place with 4 channels, because the chip reads 4 numbers
at a time. A model is a list of (weights, bias, stride). Image layers have weights
window x window x channels in x channels out; the last layer is a normal one.
"""
import numpy as np


def fold(pixels, side):
    """Rows of side x side pixels -> rows in the folded order, 4 channels together."""
    p = pixels.reshape(-1, side // 2, 2, side // 2, 2)
    return p.transpose(0, 1, 3, 2, 4).reshape(len(pixels), -1)


def windows(x, size, stride):
    """All windows of the pictures: pictures x places down x places across x numbers."""
    view = np.lib.stride_tricks.sliding_window_view(x, (size, size), axis=(1, 2))
    view = view[:, ::stride, ::stride].transpose(0, 1, 2, 4, 5, 3)
    return view.reshape(*view.shape[:3], -1)


def shapes(side, layers):
    """Height and channels before each layer, for a picture of side x side pixels."""
    result = [(side // 2, 4)]
    for window, channels, stride in layers:
        result.append(((result[-1][0] - window) // stride + 1, channels))
    return result


def start(side, layers, answers, rng):
    sizes, model = shapes(side, layers), []
    for (window, channels, stride), (_, before) in zip(layers, sizes):
        w = rng.standard_normal((window * window * before, channels)) * (2 / (window**2 * before)) ** 0.5
        model.append([w.astype(np.float32), np.zeros(channels, np.float32), stride])
    inputs = sizes[-1][0] ** 2 * sizes[-1][1]
    w = rng.standard_normal((inputs, answers)) * inputs ** -0.5
    return [*model, [w.astype(np.float32), np.zeros(answers, np.float32), 0]]


def forward(model, x, keep=False):
    """x: rows of folded pixels, 0..127. Returns the scores (and what each layer saw)."""
    side = round((x.shape[1] / 4) ** 0.5)
    x, seen = x.reshape(-1, side, side, 4).astype(np.float32) / 127, []
    for w, b, stride in model[:-1]:
        inputs = windows(x, round((len(w) / x.shape[3]) ** 0.5), stride)
        seen.append((inputs, x.shape))
        x = np.maximum(inputs @ w + b, 0)
    inputs = x.reshape(len(x), -1)
    scores = inputs @ model[-1][0] + model[-1][1]
    return (scores, seen, x) if keep else scores


def train(side, layers, batches, steps, rng, rate=0.003, smooth=0.05, drop=0.3):
    """batches give (rows of side x side pixels, answers). Returns the average of the
    model over the last steps, which is steadier than the last one."""
    model = start(side, layers, 10, rng)
    values = [v for layer in model for v in layer[:2]]
    m, v = [np.zeros_like(x) for x in values], [np.zeros_like(x) for x in values]
    average = [x.copy() for x in values]
    for step, (pixels, answers) in enumerate(batches, 1):
        scores, seen, last = forward(model, fold(pixels, side), keep=True)
        # Hide some numbers from the last layer, so it cannot lean on only a few of them.
        flat = last.reshape(len(last), -1)
        mask = (rng.random(flat.shape, dtype=np.float32) > drop) / np.float32(1 - drop)
        scores = flat * mask @ model[-1][0] + model[-1][1]
        error = np.exp(scores - scores.max(axis=1, keepdims=True))
        error /= error.sum(axis=1, keepdims=True)
        wanted = np.full_like(error, smooth / 10)
        wanted[np.arange(len(error)), answers] += 1 - smooth
        error = (error - wanted) / len(error)
        grads = [(flat * mask).T @ error, error.sum(axis=0)]
        error = ((error @ model[-1][0].T) * mask).reshape(last.shape)
        out = last
        for (w, b, stride), (inputs, before) in zip(model[-2::-1], seen[::-1]):
            error = error * (out > 0)
            flat_error = error.reshape(-1, error.shape[-1])
            grads = [inputs.reshape(-1, inputs.shape[-1]).T @ flat_error, flat_error.sum(axis=0)] + grads
            if before is seen[0][1]:
                break
            # Put the error of every window back in its place.
            window = round((len(w) / before[3]) ** 0.5)
            back = (flat_error @ w.T).reshape(*error.shape[:3], window, window, before[3])
            error = np.zeros(before, np.float32)
            down, across = back.shape[1:3]
            for i in range(window):
                for j in range(window):
                    error[:, i:i + down * stride:stride, j:j + across * stride:stride] += back[:, :, :, i, j]
            # Which numbers were above 0 before this layer.
            out = np.zeros(before, np.float32)
            view = inputs.reshape(*inputs.shape[:3], window, window, before[3])
            for i in range(window):
                for j in range(window):
                    out[:, i:i + down * stride:stride, j:j + across * stride:stride] = view[:, :, :, i, j]
        share = step / steps
        now = rate * min(1, 10 * share) * 0.5 * (1 + np.cos(np.pi * share))
        for i, g in enumerate(grads):
            m[i] += 0.1 * (g - m[i])
            v[i] += 0.001 * (g * g - v[i])
            values[i] -= now * m[i] / (1 - 0.9**step) / (np.sqrt(v[i] / (1 - 0.999**step)) + 1e-7)
            average[i] += (values[i] - average[i]) * max(0.002, 1 / step)
    return [(average[2 * i], average[2 * i + 1], layer[2]) for i, layer in enumerate(model)]
