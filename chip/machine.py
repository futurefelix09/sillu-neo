"""The chip running a program by itself: read a command, do it, move on.

Reading a command takes 1 tick. Moving data and calculating take extra ticks.
The program is kept in its own small memory, separate from the data.
"""
from math import prod

import numpy as np

from .chip import Report
from .grid import Grid
from .memory import Memory
from .program import REGISTERS, decode
from .small import packed_size, unpack
from .vector import JOBS, run_job

INT32 = np.iinfo(np.int32)


class Machine:
    def __init__(self, grid_size=4, bytes_per_tick=16, memory_bytes=4096,
                 fast=False, on_chip_bytes=None, outside_bytes_per_tick=16):
        """Addresses from on_chip_bytes upwards are outside the chip."""
        self.grid = Grid(grid_size)
        self.multiply = self.grid.multiply_fast if fast else self.grid.multiply
        self.bytes_per_tick = bytes_per_tick
        self.on_chip_bytes = memory_bytes if on_chip_bytes is None else on_chip_bytes
        self.outside_bytes_per_tick = outside_bytes_per_tick
        self.data = np.zeros(memory_bytes, dtype=np.uint8)

    def is_outside(self, address):
        return address >= self.on_chip_bytes

    def write(self, address, array):
        """Put an array into the chip's memory before running a program."""
        raw = np.frombuffer(np.ascontiguousarray(array).tobytes(), np.uint8)
        self._check(address, raw.size)
        self.data[address:address + raw.size] = raw

    def read(self, address, shape, dtype=np.int32):
        """Take an array out of the chip's memory after running a program."""
        size = prod(shape) * np.dtype(dtype).itemsize
        self._check(address, size)
        return np.frombuffer(self.data[address:address + size].tobytes(),
                             dtype).reshape(shape)

    def _check(self, address, size):
        if address < 0 or address + size > self.data.size:
            raise ValueError(f"address {address} is outside the memory")

    def _load_block(self, address, row_step):
        steps = np.arange(self.grid.size)
        places = address + steps[:, None] * row_step + steps
        if places.min() < 0 or places.max() >= self.data.size:
            raise ValueError(f"address {address} is outside the memory")
        return self.data.view(np.int8)[places]

    def _save_block(self, address, row_step, block):
        rows, size = len(block), block[0].nbytes
        if row_step < size:  # overlapping rows: later ones win, as on the chip
            for i in range(rows):
                self.write(address + i * row_step, block[i])
            return
        self._check(address, (rows - 1) * row_step + size)
        place = np.ndarray((rows, size), np.uint8, self.data, address, (row_step, 1))
        place[:] = block.view(np.uint8).reshape(rows, size)

    def run(self, program, max_commands=1_000_000, position=0):
        """Run until STOP and return a Report. position is put in r7."""
        n = self.grid.size
        registers = [0] * REGISTERS
        registers[7] = position
        a = np.zeros((n, n), dtype=np.int8)
        b = np.zeros((n, n), dtype=np.int8)
        totals = np.zeros((n, n), dtype=np.int32)
        memory = Memory(self.bytes_per_tick, self.outside_bytes_per_tick)
        calc_ticks = multiplications = zeros = commands = shift = 0
        vector_ops = decoded = 0
        line = 0

        while True:
            if line >= len(program):
                raise ValueError("the program ended without STOP")
            if commands >= max_commands:
                raise RuntimeError("the program did not stop")
            name, r, value = decode(program[line])
            line += 1
            commands += 1

            if name == "STOP":
                return Report(n, calc_ticks, memory.ticks, multiplications,
                              memory.bytes_loaded, memory.bytes_saved, commands,
                              zeros, memory.outside_bytes, vector_ops, decoded)
            elif name == "SET":
                registers[r] = value
            elif name == "ADD":
                registers[r] += value
                if not INT32.min <= registers[r] <= INT32.max:
                    raise OverflowError("a register went past 32 bits")
            elif name == "SWAP":
                registers[0], registers[r] = registers[r], registers[0]
            elif name == "LOADA":
                a = self._load_block(registers[r], value)
                memory.load(a.nbytes, self.is_outside(registers[r]))
            elif name == "LOADB":
                b = self._load_block(registers[r], value)
                memory.load(b.nbytes, self.is_outside(registers[r]))
            elif name == "VEC":
                before = memory.ticks
                ops = run_job(self, memory, JOBS[r], value, registers)
                ticks = -(-ops // n)  # one multiply-add per lane per tick
                # Moving data overlaps the work, so only extra time is waiting.
                memory.ticks = max(before, memory.ticks - ticks)
                calc_ticks += ticks
                vector_ops += ops
            elif name in ("MUL", "STREAM", "STREAM4"):
                before = memory.ticks
                if name == "MUL" and a is None:
                    raise ValueError("ONE used the blocks, so load A and B again")
                if name != "MUL":
                    a = self.read(registers[1], (n, value), np.int8)
                    if name == "STREAM":
                        size = value * n
                        b = self.read(registers[2], (value, n), np.int8)
                    else:
                        size = packed_size(value, n)
                        b = unpack(self.read(registers[2], (size,), np.uint8), value, n)
                        decoded += b.size
                    memory.load(a.nbytes, self.is_outside(registers[1]))
                    memory.load(size, self.is_outside(registers[2]))
                result, ticks, count, zero = self.multiply(a, b)
                # Streaming fetches while it calculates.
                memory.ticks = max(before, memory.ticks - ticks)
                new = totals.astype(np.int64) + result
                if new.min() < INT32.min or new.max() > INT32.max:
                    raise OverflowError("a total went past 32 bits")
                totals = new.astype(np.int32)
                calc_ticks += ticks
                multiplications += count
                zeros += zero
            elif name == "ONE":
                # One row of A (at the register) times B (at r2, in grid order).
                # Rows of B that would be multiplied by 0 are never fetched.
                if value <= 0 or value % n:
                    raise ValueError("ONE needs a multiple of the grid size")
                one = self.read(registers[r], (value,), np.int8)
                rows = np.flatnonzero(one)
                used = self.read(registers[2], (value, n), np.int8)[rows]
                memory.load(one.nbytes, self.is_outside(registers[r]))
                memory.load(used.nbytes, self.is_outside(registers[2]))
                new = totals[0] + one[rows].astype(np.int64) @ used
                if new.min() < INT32.min or new.max() > INT32.max:
                    raise OverflowError("a total went past 32 bits")
                totals[0] = new
                calc_ticks += 1  # the last sum; the others overlap fetching
                multiplications += used.size
                zeros += used.size - np.count_nonzero(used)
                a = b = None  # it borrows the space of the two blocks
            elif name == "BIAS":
                row = self.read(registers[r], (n,))
                totals = np.tile(row, (n, 1))
                memory.load(row.nbytes, self.is_outside(registers[r]))
            elif name == "SHIFT":
                if not 0 <= value < 32:
                    raise ValueError("SHIFT must be from 0 to 31")
                shift = value
            elif name in ("SAVE", "SAVE8"):
                out = totals
                if name == "SAVE8":
                    # Round, shrink, and turn negatives into 0 (called "ReLU").
                    half = (1 << shift) >> 1
                    out = (totals.astype(np.int64) + half) >> shift
                    out = np.clip(out, 0, 127).astype(np.int8)
                self._save_block(registers[r], value, out)
                memory.save(out.nbytes, self.is_outside(registers[r]))
                totals = np.zeros((n, n), dtype=np.int32)
            elif name == "LOOP":
                registers[r] -= 1
                if registers[r] > 0:
                    line = value
