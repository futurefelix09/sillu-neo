"""Trains small AI models with NumPy.

A model is a list of (weights, bias) layers, as chip/compiler.py expects.
"""
import numpy as np

from .data import crop


def digit_batches(images, labels, side, rng, epochs, batch=128):
    """Give out shuffled training pictures, moved by up to 1 pixel each time,
    so the model learns shapes and not exact places."""
    for _ in range(epochs):
        order = rng.permutation(len(images))
        for start in range(0, len(images) - batch + 1, batch):
            pick = order[start:start + batch]
            moved = np.roll(images[pick], rng.integers(-1, 2, 2), axis=(1, 2))
            yield crop(moved, side), labels[pick]


def varied_batches(images, labels, side, rng, epochs, batch=128):
    """Like digit_batches, but every picture is also turned, stretched, slanted
    and moved a little, so the model meets many more ways of writing."""
    flat = images.reshape(-1).astype(np.float32)
    y, x = (np.mgrid[:side, :side].reshape(2, 1, -1) - (side - 1) / 2).astype(np.float32)
    for _ in range(epochs):
        order = rng.permutation(len(images))
        for start in range(0, len(images) - batch + 1, batch):
            pick = order[start:start + batch]
            turn, slant, wide, tall = (rng.standard_normal((4, batch, 1)).astype(np.float32)
                                       * np.float32([0.12, 0.12, 0.08, 0.08])[:, None, None])
            move = rng.uniform(-1.5, 1.5, (2, batch, 1)).astype(np.float32) + 13.5
            sin, cos = np.sin(turn), np.cos(turn)
            px = np.clip((1 + wide) * (cos * x + (slant - sin) * y) + move[0], 0, 26.99)
            py = np.clip((1 + tall) * (sin * x + cos * y) + move[1], 0, 26.99)
            left, top = px.astype(np.int32), py.astype(np.int32)
            px, py = px - left, py - top
            place = pick[:, None] * 784 + top * 28 + left
            above = flat[place] * (1 - px) + flat[place + 1] * px
            below = flat[place + 28] * (1 - px) + flat[place + 29] * px
            yield above * (1 - py) + below * py, labels[pick]


def train(sizes, batches, steps, rng, use_bias=True):
    """sizes: numbers per layer, such as [400, 128, 10]. Inputs are 0..127.
    An answer is a digit, or a row of 10 shares (half 3 and half 4, for example)."""
    count = len(sizes) - 1
    w = [(rng.standard_normal((a, b)) * (2 / a) ** 0.5).astype(np.float32)
         for a, b in zip(sizes, sizes[1:])]
    bias = [np.zeros(b, dtype=np.float32) for b in sizes[1:]]
    values = w + bias if use_bias else w
    m = [np.zeros_like(x) for x in values]
    v = [np.zeros_like(x) for x in values]

    for step, (x, answers) in enumerate(batches, 1):
        # Forward: work out the scores.
        passed = [x.astype(np.float32) / 127]
        for i in range(count):
            out = passed[-1] @ w[i] + bias[i]
            passed.append(np.maximum(out, 0) if i < count - 1 else out)
        scores = passed.pop()

        # Backward: find how each number should change.
        error = np.exp(scores - scores.max(axis=1, keepdims=True))
        error /= error.sum(axis=1, keepdims=True)
        if answers.ndim == 2:
            error -= answers
        else:
            error[np.arange(len(x)), answers] -= 1
        error /= len(x)
        grads = [None] * (2 * count)
        for i in reversed(range(count)):
            grads[i] = passed[i].T @ error
            grads[count + i] = error.sum(axis=0)
            if i:
                error = (error @ w[i].T) * (passed[i] > 0)

        rate = 0.002 * (1 - step / (steps + 1))  # smaller steps near the end
        for i in range(len(values)):  # the "Adam" training method
            g = grads[i]
            m[i] += 0.1 * (g - m[i])
            v[i] += 0.001 * (g * g - v[i])
            values[i] -= rate * (m[i] / (1 - 0.9**step)
                                 / (np.sqrt(v[i] / (1 - 0.999**step)) + 1e-8))
    return [(w[i], bias[i] if use_bias else None) for i in range(count)]


def predict(layers, pixels):
    """Answers from the normal model, using decimals."""
    x = pixels.astype(np.float32) / 127
    for i, (w, b) in enumerate(layers):
        x = x @ w + (0 if b is None else b)
        if i < len(layers) - 1:
            x = np.maximum(x, 0)
    return x.argmax(axis=1)
