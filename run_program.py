"""Let the chip run programs/multiply_8x8.txt by itself."""
from pathlib import Path

import numpy as np

from chip import Machine, assemble, decode

text = (Path(__file__).parent / "programs" / "multiply_8x8.txt").read_text()
program = assemble(text)

print("The program, as the chip sees it:")
for i, word in enumerate(program):
    name, register, value = decode(word)
    print(f"  {i:>2}  {word:08x}  {name:<5} r{register}, {value}")

rng = np.random.default_rng(0)
a, b = rng.integers(-128, 128, (2, 8, 8), dtype=np.int8)

machine = Machine(grid_size=4, bytes_per_tick=16)
machine.write(0, a)
machine.write(64, b)
r = machine.run(program)
answer = machine.read(128, (8, 8))

print("\nThe chip's answer:")
print(answer)
correct = np.array_equal(answer, a.astype(np.int64) @ b.astype(np.int64))
print("\nMatches NumPy:", "yes" if correct else "NO")
print(f"Calculating:      {r.calc_ticks:>4} ticks")
print(f"Moving data:      {r.waiting_ticks:>4} ticks")
print(f"Reading commands: {r.command_ticks:>4} ticks")
print(f"Total:            {r.total_ticks:>4} ticks")
