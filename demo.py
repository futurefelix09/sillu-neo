"""Run the simulated chip. Change the settings below and run it again."""
import numpy as np

from chip import Chip

MATRIX_SIZE = 32
CLOCK_MHZ = 1000
# (grid size, memory speed in bytes per tick)
DESIGNS = [(4, 4), (4, 16), (4, 64), (16, 16), (16, 64), (16, 256)]

rng = np.random.default_rng(0)
a, b = rng.integers(-128, 128, (2, MATRIX_SIZE, MATRIX_SIZE))
correct = a.astype(np.int64) @ b.astype(np.int64)

print(f"Multiplying two {MATRIX_SIZE}x{MATRIX_SIZE} matrices at {CLOCK_MHZ} MHz")
print("Speeds are estimates from a simulation, not a real chip.\n")
print(f"{'Grid':>7} {'Memory':>8} {'Working':>8} {'Waiting':>8} {'Total':>7} "
      f"{'Busy':>6} {'Speed':>8}  Answer")
print(f"{'':>7} {'B/tick':>8} {'ticks':>8} {'ticks':>8} {'ticks':>7} "
      f"{'':>6} {'GOPS':>8}")
for size, speed in DESIGNS:
    answer, r = Chip(size, speed).multiply(a, b)
    result = "correct" if np.array_equal(answer, correct) else "WRONG"
    print(f"{f'{size}x{size}':>7} {speed:>8} {r.calc_ticks:>8} "
          f"{r.waiting_ticks:>8} {r.total_ticks:>7} {r.busy_percent:>5.1f}% "
          f"{r.speed_gops(CLOCK_MHZ):>8.1f}  {result}")
