"""The translator for AI models with image layers (convolutions).

An image layer slides a small window over the picture. For every place of the window it
multiplies what it sees by the same weights. The chip needs no new circuits for this: the
ONE command multiplies one row of numbers, so a 3x3 window takes three ONE commands.

A picture is stored row by row, and all channels of one place lie next to each other.
A model is a list of (weights, bias, stride), as in digits/image_model.py. The last layer
is a normal one and has stride 0.
"""
import numpy as np

from .compiler import _round_up
from .machine import Machine
from .program import assemble

N = 4  # the grid is 4x4


def look(numbers, window, stride):
    """What the window sees: pictures x places down x places across x numbers."""
    view = np.lib.stride_tricks.sliding_window_view(numbers, (window, window), axis=(1, 2))
    view = view[:, ::stride, ::stride].transpose(0, 1, 2, 4, 5, 3)
    return view.reshape(*view.shape[:3], -1)


class ImageModel:
    """A model with image layers that is ready to run on the chip."""

    batch, n = 1, N

    def __init__(self, layers, side, channels, examples=None, shifts=None, input_scale=1 / 127):
        """side: places down and across. examples: typical inputs (int8), used to choose how
        much to shrink the numbers. shifts: from an earlier translation, instead of examples."""
        self.side, self.channels = side, channels
        numbers = None if examples is None else self._picture(np.asarray(examples).astype(np.int64))
        self.layers, self.windows, scale = [], [], input_scale
        size, depth = side, channels
        for i, (weights, bias, stride) in enumerate(layers):
            last = i == len(layers) - 1
            window = 0 if last else round((len(weights) / depth) ** 0.5)
            expected = size * size * depth if last else window * window * depth
            if len(weights) != expected or depth % N or (not last and weights.shape[1] % N):
                raise ValueError(f"layer {i + 1}: does not fit the layer before it")
            step = float(np.abs(weights).max()) / 127 or 1.0
            scale *= step
            w, b = np.rint(weights / step).astype(np.int8), np.rint(bias / scale).astype(np.int32)
            shift = 0
            if not last:
                if shifts is not None:
                    shift = shifts[i]
                else:
                    totals = look(numbers, window, stride) @ w.astype(np.int64) + b
                    while np.percentile(np.maximum(totals, 0), 99.95) / 2**shift > 127:
                        shift += 1
                    numbers = shrink(totals, shift)
                scale *= 2**shift
                self.windows.append((window, stride, size, depth))
                size, depth = (size - window) // stride + 1, weights.shape[1]
            self.layers.append((w, b, shift))
        self.shifts = [shift for _, _, shift in self.layers]
        self.output_scale = scale
        self._write_program()

    def _picture(self, inputs):
        return inputs.reshape(len(inputs), self.side, self.side, self.channels)

    def _write_program(self):
        # Results of the layers take turns at the two ends of one area of memory. Saving
        # writes four rows and only the first counts, so there is some room at the end.
        shapes = [(size, depth) for _, _, size, depth in self.windows]
        window, stride, size, _ = self.windows[-1]
        shapes.append(((size - window) // stride + 1, self.layers[-2][0].shape[1]))
        answers = self.layers[-1][0].shape[1]
        space = [s * s * c + 3 * N for s, c in shapes] + [4 * _round_up(answers, N) + 12 * N]
        area = max(a + b for a, b in zip(space, space[1:]))
        self.sizes = [s * s * c for s, c in shapes] + [answers]
        self.places = [0 if i % 2 == 0 else area - s for i, s in enumerate(space)]

        text, to_store, position = [], [], area
        for i, (w, b, shift) in enumerate(self.layers):
            outputs = _round_up(w.shape[1], N)
            b = np.pad(b, (0, outputs - len(b)))
            w = np.pad(w, ((0, 0), (0, outputs - w.shape[1])))
            w = np.ascontiguousarray(w.reshape(len(w), -1, N).transpose(1, 0, 2))
            bias_at, weights_at = position, position + b.nbytes
            to_store += [(bias_at, b), (weights_at, w)]
            position = weights_at + w.nbytes
            name, read, save = f"_{i + 1}", self.places[i], self.places[i + 1]
            if i < len(self.windows):
                window, stride, size, depth = self.windows[i]
                row, seen, count = size * depth, window * depth, (size - window) // stride + 1
                text += [f"# Layer {i + 1}: a {window}x{window} window at {count}x{count} places, {outputs} outputs",
                         f"SHIFT {shift}", f"SET r1, {read}", f"SET r3, {save}", f"SET r5, {count}",
                         f"row{name}:", f"SET r6, {count}",
                         f"place{name}:", f"SET r2, {weights_at}", f"SET r4, {bias_at}",
                         f"SET r0, {outputs // N}",
                         f"four{name}:", "BIAS r4", f"ADD r4, {4 * N}"]
                for r in range(window):
                    text += [f"ONE r1, {seen}", f"ADD r2, {seen * N}",
                             f"ADD r1, {row if r < window - 1 else -row * (window - 1)}"]
                text += [f"SAVE8 r3, {N}", f"ADD r3, {N}", f"LOOP r0, four{name}",
                         f"ADD r1, {stride * depth}", f"LOOP r6, place{name}",
                         f"ADD r1, {stride * row - count * stride * depth}", f"LOOP r5, row{name}"]
            else:
                text += [f"# Layer {i + 1}: {len(self.layers[i][0])} inputs, {outputs} outputs",
                         f"SET r1, {read}", f"SET r2, {weights_at}", f"SET r3, {save}",
                         f"SET r4, {bias_at}", f"SET r5, {outputs // N}",
                         f"four{name}:", "BIAS r4", f"ADD r4, {4 * N}", f"ONE r1, {len(self.layers[i][0])}",
                         f"ADD r2, {len(self.layers[i][0]) * N}", f"SAVE r3, {4 * N}", f"ADD r3, {4 * N}",
                         f"LOOP r5, four{name}"]
        self.text = "\n".join([*text, "STOP"])
        self.memory_bytes = position
        self.program = self.machine = None
        if position >= 1 << 23:             # too big for this engine, but not for the fast one with a RAM
            return
        self.program = assemble(self.text)
        self.machine = Machine(N, bytes_per_tick=N, memory_bytes=position, fast=True)
        for place, numbers in to_store:
            self.machine.write(place, numbers)

    def run(self, inputs):
        """Run on the simulated chip, one at a time. Returns (scores, reports)."""
        inputs = np.asarray(inputs)
        if inputs.dtype != np.int8 or inputs.ndim != 2 or inputs.shape[1] != self.sizes[0]:
            raise ValueError(f"inputs must be rows of {self.sizes[0]} 8-bit whole numbers (int8)")
        scores, reports = [], []
        for one in inputs:
            self.machine.write(self.places[0], one)
            reports.append(self.machine.run(self.program))
            scores.append(self.machine.read(self.places[-1], (self.sizes[-1],)))
        return np.array(scores), reports

    def scores(self, inputs):
        """The same scores, worked out quickly for many inputs at once."""
        result = []
        for part in np.array_split(np.asarray(inputs), len(inputs) // 500 + 1):
            x = self._picture(part.astype(np.float32))
            for (w, b, shift), (window, stride, _, _) in zip(self.layers, self.windows):
                # 32-bit decimals are exact here: every total stays far below 2^24.
                totals = np.rint(look(x, window, stride) @ w.astype(np.float32)).astype(np.int64) + b
                x = shrink(totals, shift).astype(np.float32)
            w, b, _ = self.layers[-1]
            result.append(x.reshape(len(x), -1).astype(np.int64) @ w.astype(np.int64) + b)
        return np.concatenate(result)


def shrink(totals, shift):
    """What SAVE8 does: round, divide by 2 "shift" times, and keep 0 to 127."""
    return np.clip(totals + ((1 << shift) >> 1) >> shift, 0, 127)
