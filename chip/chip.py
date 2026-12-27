"""The whole chip: grid + memory. Cuts big matrices into grid-sized pieces."""
from dataclasses import dataclass

import numpy as np

from .grid import Grid
from .memory import Memory


@dataclass
class Report:
    grid_size: int
    calc_ticks: int
    waiting_ticks: int
    multiplications: int
    bytes_loaded: int
    bytes_saved: int
    command_ticks: int = 0  # reading commands; only used when running a program
    zero_multiplications: int = 0  # an input was 0, so the work can be skipped
    outside_bytes: int = 0  # how many of the bytes moved used outside memory
    vector_ops: int = 0  # multiply-adds done by the vector unit
    decoded_weights: int = 0  # 4-bit weights turned back into 8 bits

    @property
    def total_ticks(self):
        return self.calc_ticks + self.waiting_ticks + self.command_ticks

    @property
    def busy_percent(self):
        """Work done, compared with every calculator working on every tick."""
        return 100 * self.multiplications / (self.grid_size**2 * self.total_ticks)

    def speed_gops(self, clock_mhz):
        """Estimated billions of operations per second (multiply + add = 2)."""
        return 2 * self.multiplications / self.total_ticks * clock_mhz / 1000


def _as_int8(matrix, name):
    matrix = np.asarray(matrix)
    if matrix.ndim != 2 or 0 in matrix.shape:
        raise ValueError(f"{name} must be a non-empty 2D matrix")
    if not np.issubdtype(matrix.dtype, np.integer):
        raise ValueError(f"{name} must contain whole numbers")
    if matrix.min() < -128 or matrix.max() > 127:
        raise ValueError(f"{name} must contain numbers from -128 to 127")
    return matrix.astype(np.int8)


class Chip:
    def __init__(self, grid_size=4, bytes_per_tick=16):
        self.grid = Grid(grid_size)
        self.bytes_per_tick = bytes_per_tick

    def multiply(self, a, b):
        """Return (a x b, Report).

        Each piece loads its inputs, calculates, then saves its answer, one
        after another. Inputs are loaded again for every piece that needs them.
        """
        a, b = _as_int8(a, "A"), _as_int8(b, "B")
        if a.shape[1] != b.shape[0]:
            raise ValueError("columns of A must equal rows of B")

        n = self.grid.size
        memory = Memory(self.bytes_per_tick)
        answer = np.zeros((a.shape[0], b.shape[1]), dtype=np.int32)
        calc_ticks = multiplications = zeros = 0

        for r in range(0, a.shape[0], n):
            for c in range(0, b.shape[1], n):
                a_piece, b_piece = a[r:r + n], b[:, c:c + n]
                memory.load(a_piece.nbytes + b_piece.nbytes)
                totals, ticks, count, zero = self.grid.multiply(a_piece, b_piece)
                memory.save(totals.nbytes)
                answer[r:r + n, c:c + n] = totals
                calc_ticks += ticks
                multiplications += count
                zeros += zero

        return answer, Report(n, calc_ticks, memory.ticks, multiplications,
                              memory.bytes_loaded, memory.bytes_saved,
                              zero_multiplications=zeros)
