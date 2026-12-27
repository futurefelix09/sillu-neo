"""The calculator grid (a "systolic array"), simulated one clock tick at a time.

Each calculator multiplies two numbers and adds the result to its own total.
Numbers from A enter at the left and move right. Numbers from B enter at the
top and move down. Row i and column j start i and j ticks late, so the right
pairs of numbers meet in the right calculator.
"""
import numpy as np

# Largest number of additions that can never overflow a 32-bit total,
# even when every product is (-128) * (-128).
MAX_DEPTH = (2**31 - 1) // (128 * 128)


class Grid:
    def __init__(self, size=4):
        if size < 1:
            raise ValueError("grid size must be at least 1")
        self.size = size

    def multiply(self, a, b):
        """Multiply INT8 matrices a (rows x depth) and b (depth x cols).

        The result must fit on the grid.
        Returns (totals, ticks, multiplications, multiplications by zero).
        """
        rows, depth = a.shape
        cols = b.shape[1]
        n = self.size
        if rows > n or cols > n:
            raise ValueError("this piece is bigger than the grid")
        if depth > MAX_DEPTH:
            raise ValueError("too many additions for a 32-bit total")

        # What every calculator is holding right now.
        a_reg = np.zeros((n, n), dtype=np.int8)
        b_reg = np.zeros((n, n), dtype=np.int8)
        a_real = np.zeros((n, n), dtype=bool)  # a real number, or just empty?
        b_real = np.zeros((n, n), dtype=bool)
        totals = np.zeros((n, n), dtype=np.int32)
        multiplications = zeros = 0

        # The last pair meets in the bottom-right calculator on this tick.
        ticks = depth + rows + cols - 2
        for t in range(ticks):
            # Everything moves by one calculator.
            for reg in (a_reg, a_real):
                reg[:, 1:] = reg[:, :-1].copy()
                reg[:, 0] = 0
            for reg in (b_reg, b_real):
                reg[1:, :] = reg[:-1, :].copy()
                reg[0, :] = 0

            # New numbers enter at the edges.
            for i in range(rows):
                if 0 <= t - i < depth:
                    a_reg[i, 0] = a[i, t - i]
                    a_real[i, 0] = True
            for j in range(cols):
                if 0 <= t - j < depth:
                    b_reg[0, j] = b[t - j, j]
                    b_real[0, j] = True

            # Every calculator holding two real numbers does its work.
            working = a_real & b_real
            product = a_reg.astype(np.int32) * b_reg.astype(np.int32)
            totals += np.where(working, product, 0).astype(np.int32)
            multiplications += int(working.sum())
            zeros += int((working & ((a_reg == 0) | (b_reg == 0))).sum())

        return totals[:rows, :cols].copy(), ticks, multiplications, zeros

    def multiply_fast(self, a, b):
        """Same results as multiply(), without simulating every tick.

        Used for long runs. The tests check that both always agree.
        """
        rows, depth = a.shape
        cols = b.shape[1]
        if rows > self.size or cols > self.size or depth > MAX_DEPTH:
            raise ValueError("this piece does not fit the grid")
        # Decimals are quicker to multiply here, and still exact: whole numbers up
        # to 2**24 fit in a float32, and totals cannot pass 128 * 128 * depth.
        kind = np.float32 if depth <= 1024 else np.float64
        x, y = a.astype(kind), b.astype(kind)
        totals = (x @ y).astype(np.int32)
        count = rows * depth * cols
        useful = int(np.count_nonzero(x, axis=0) @ np.count_nonzero(y, axis=1))
        return totals, depth + rows + cols - 2, count, count - useful
