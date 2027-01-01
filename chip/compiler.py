"""The translator: turns a trained AI model into commands for the chip.

A model is a list of layers. Each layer is (weights, bias):
  weights: decimal numbers, one row per input and one column per output
  bias:    one decimal number per output, or None
Every layer except the last is followed by ReLU (negatives become 0).
"""
from dataclasses import fields

import numpy as np

from .chip import Report
from .machine import INT32, Machine
from .program import assemble


def _round_up(value, step):
    return -(-value // step) * step


def _shrink(layers, examples, input_scale, shifts=None):
    """Turn decimals into whole numbers the chip can use.

    Returns ([(8-bit weights, 32-bit bias, shift)], output scale). A chip
    number multiplied by its scale is roughly the original decimal number.
    """
    small, scale = [], input_scale
    numbers = examples.astype(np.int64)
    for i, (weights, bias) in enumerate(layers):
        step = float(np.abs(weights).max()) / 127 or 1.0
        w = np.rint(weights / step).astype(np.int8)
        scale *= step
        b = np.zeros(w.shape[1]) if bias is None else np.rint(bias / scale)
        if np.abs(b).max() > INT32.max:
            raise ValueError(f"layer {i + 1}: a bias is too big for 32 bits")
        b = b.astype(np.int32)

        shift = 0
        if shifts is not None:  # chosen earlier, so no examples are needed
            shift = shifts[i]
            scale *= 2**shift
        elif i < len(layers) - 1:
            # Try the examples, and shrink so nearly all totals fit in 0..127.
            totals = numbers @ w.astype(np.int64) + b
            high = np.percentile(np.maximum(totals, 0), 99.9)
            while high / 2**shift > 127:
                shift += 1
            numbers = np.clip((totals + ((1 << shift) >> 1)) >> shift, 0, 127)
            scale *= 2**shift
        small.append((w, b, shift))
    return small, scale


def _layer_commands(i, n, inputs, weights, bias, outputs, depth, cols, shift, last):
    size = 4 if last else 1  # bytes per saved number
    lines = [
        f"# Layer {i}: {depth} inputs, {cols} outputs",
        f"SET r1, {inputs}",
        f"SET r2, {weights}",
        f"SET r3, {outputs}",
        f"SET r5, {cols // n}",
    ]
    if bias is not None:
        lines.append(f"SET r4, {bias}")
    if not last:
        lines.append(f"SHIFT {shift}")
    lines.append(f"block{i}:")
    if bias is not None:
        lines += ["BIAS r4", f"ADD r4, {4 * n}"]
    lines += [
        f"SET r6, {depth // n}",
        f"multiply{i}:",
        f"LOADA r1, {depth}",
        f"LOADB r2, {cols}",
        "MUL",
        f"ADD r1, {n}",
        f"ADD r2, {n * cols}",
        f"LOOP r6, multiply{i}",
        f"{'SAVE' if last else 'SAVE8'} r3, {cols * size}",
        f"ADD r3, {n * size}",
        f"ADD r1, {-depth}",
        f"ADD r2, {n - depth * cols}",
        f"LOOP r5, block{i}",
    ]
    return lines


def _one_layer_commands(i, n, inputs, weights, bias, outputs, depth, cols, shift, last):
    """The same work for a single input. Weights are stored in grid order."""
    size = 4 if last else 1
    lines = [f"# Layer {i}: {depth} inputs, {cols} outputs", f"SET r1, {inputs}",
             f"SET r2, {weights}", f"SET r3, {outputs}", f"SET r5, {cols // n}"]
    if bias is not None:
        lines.append(f"SET r4, {bias}")
    if not last:
        lines.append(f"SHIFT {shift}")
    lines.append(f"block{i}:")
    if bias is not None:
        lines += ["BIAS r4", f"ADD r4, {4 * n}"]
    return lines + [f"ONE r1, {depth}", f"{'SAVE' if last else 'SAVE8'} r3, {cols * size}",
                    f"ADD r3, {n * size}", f"ADD r2, {depth * n}", f"LOOP r5, block{i}"]


class CompiledModel:
    """A model that is ready to run on the chip. Made by compile_model()."""

    def __init__(self, layers, examples, input_scale, grid_size, fast, one_at_a_time,
                 shifts=None):
        layers = [(np.asarray(w, dtype=np.float64),
                   None if b is None else np.asarray(b, dtype=np.float64))
                  for w, b in layers]
        if shifts is not None:
            if len(shifts) != len(layers) or not all(0 <= s < 32 for s in shifts) or shifts[-1]:
                raise ValueError("needs one shift per layer, and 0 for the last")
            examples = np.zeros((1, len(layers[0][0])) if layers else (1, 1), dtype=np.int8)
        examples = self._check(layers, np.asarray(examples))
        self.layers, self.output_scale = _shrink(layers, examples, input_scale, shifts)
        self.shifts = [shift for _, _, shift in self.layers]

        # The grid works on whole blocks, so round every size up to fit.
        n = self.n = grid_size
        self.batch = 1 if one_at_a_time else n  # inputs per run
        self.fast = fast
        self.sizes = [layers[0][0].shape[0]] + [w.shape[1] for w, _ in layers]
        padded = self.padded = [_round_up(s, n) for s in self.sizes]
        self._write_program()

    def _write_program(self):
        n, padded, count, one_at_a_time = self.n, self.padded, len(self.layers), self.batch == 1
        write = _one_layer_commands if one_at_a_time else _layer_commands

        # Numbers passed between layers share one area of memory. They take
        # turns at its two ends, so a layer never overwrites its own inputs.
        space = [n * s for s in padded]
        space[0] = self.batch * padded[0]
        space[-1] *= 4  # the final scores are 4 bytes each
        area = max(space[i] + space[i + 1] for i in range(count))
        self.places = [0 if i % 2 == 0 else area - space[i] for i in range(count + 1)]

        # Biases and weights stay in memory after that shared area.
        position = _round_up(area, 4)
        text, to_store = [], []
        for i, (w, b, shift) in enumerate(self.layers):
            bias_place = None
            if b.any():
                b = np.pad(b, (0, padded[i + 1] - len(b)))
                bias_place = position
                to_store.append((position, b))
                position += b.nbytes
            w = np.pad(w, ((0, padded[i] - w.shape[0]), (0, padded[i + 1] - w.shape[1])))
            if one_at_a_time:  # grid order: n columns at a time
                w = np.ascontiguousarray(w.reshape(len(w), -1, n).transpose(1, 0, 2))
            to_store.append((position, w))
            text += write(i + 1, n, self.places[i], position, bias_place,
                                    self.places[i + 1], padded[i], padded[i + 1],
                                    shift, last=i == count - 1)
            position = _round_up(position + w.nbytes, 4)

        self.text = "\n".join(text + ["STOP"])
        self.program = assemble(self.text)
        self.memory_bytes = position
        self.machine = Machine(n, bytes_per_tick=n if one_at_a_time else 2 * n, memory_bytes=position, fast=self.fast)
        for place, numbers in to_store:
            self.machine.write(place, numbers)

    @staticmethod
    def _check(layers, examples):
        if not layers:
            raise ValueError("the model has no layers")
        for i, (w, b) in enumerate(layers, 1):
            if w.ndim != 2 or 0 in w.shape:
                raise ValueError(f"layer {i}: weights must be a non-empty 2D matrix")
            if b is not None and b.shape != (w.shape[1],):
                raise ValueError(f"layer {i}: needs one bias per output")
            if not np.isfinite(w).all() or (b is not None and not np.isfinite(b).all()):
                raise ValueError(f"layer {i}: contains numbers that are not finite")
            if i > 1 and w.shape[0] != layers[i - 2][0].shape[1]:
                raise ValueError(f"layer {i}: does not fit the layer before it")
        return CompiledModel._check_inputs(examples, layers[0][0].shape[0])

    @staticmethod
    def _check_inputs(inputs, width):
        if inputs.dtype != np.int8 or inputs.ndim != 2 or not len(inputs):
            raise ValueError("inputs must be rows of 8-bit whole numbers (int8)")
        if inputs.shape[1] != width:
            raise ValueError(f"the model needs {width} numbers per input")
        return inputs

    def run(self, inputs):
        """Run any number of inputs. Returns (scores, Report)."""
        inputs = self._check_inputs(np.asarray(inputs), self.sizes[0])
        n, answers, reports = self.n, [], []
        for start in range(0, len(inputs), self.batch):
            part = inputs[start:start + self.batch]
            batch = np.zeros((self.batch, self.padded[0]), dtype=np.int8)
            batch[:len(part), :part.shape[1]] = part
            self.machine.write(self.places[0], batch)
            reports.append(self.machine.run(self.program))
            scores = self.machine.read(self.places[-1], (n, self.padded[-1]))
            answers.append(scores[:len(part), :self.sizes[-1]])
        total = Report(n, *(sum(getattr(r, f.name) for r in reports)
                            for f in fields(Report)[1:]))
        return np.concatenate(answers), total


def compile_model(layers, examples, input_scale=1 / 127, grid_size=16, fast=True,
                  one_at_a_time=False, shifts=None):
    """Translate a model for the chip.

    examples:    typical inputs (int8), used to choose how much to shrink numbers
    input_scale: what an input of 1 meant during training (1/127 if 127 was 1.0)
    one_at_a_time: best when inputs arrive one by one, and many numbers are 0
    shifts:      model.shifts from an earlier translation, to use instead of examples
    """
    return CompiledModel(layers, examples, input_scale, grid_size, fast,
                         one_at_a_time, shifts)
