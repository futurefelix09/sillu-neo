"""The simulated chip reads 10,000 handwritten digits it has never seen."""
from pathlib import Path

import numpy as np

from chip import compile_model, energy_nj
from digits.data import crop, load
from digits.model import predict

CLOCK_MHZ = 100

saved = np.load(Path(__file__).parent / "digits" / "model.npz")
side = int(saved["side"])
layers = [(saved["w1"], None), (saved["w2"], None)]
examples = crop(load("train")[0][:2000], side)
images, labels = load("t10k")
pixels = crop(images, side)

reader = compile_model(layers, examples)
scores, r = reader.run(pixels)
guesses = scores.argmax(axis=1)

print("One test image, as the chip sees it:")
for row in pixels[0].reshape(side, side):
    print("  " + "".join(" .:*#"[value // 26] * 2 for value in row))
print(f"The chip says: {guesses[0]}   Correct answer: {labels[0]}\n")

# Long runs use the fast mode. Check it against the tick-by-tick simulation.
slow_scores, slow = compile_model(layers, examples, fast=False).run(pixels[:16])
fast_scores, fast = reader.run(pixels[:16])
same = np.array_equal(slow_scores, fast_scores) and slow == fast
print("Fast mode matches tick-by-tick simulation:", "yes" if same else "NO")

normal = predict(layers, pixels)
print(f"Accuracy on a normal computer: {100 * (normal == labels).mean():.2f}%")
print(f"Accuracy on the chip:          {100 * (guesses == labels).mean():.2f}%"
      f"  ({(guesses != labels).sum()} mistakes in {len(labels):,})\n")

print("Estimated energy per image (nanojoules), same network and same answers:")
total = {}
for name, on_chip, skip in [("Basic: memory outside, no skipping", False, False),
                            ("Memory on the chip", True, False),
                            ("Memory on the chip + skip zeros", True, True)]:
    parts = energy_nj(r, reader.memory_bytes, pixels.size, on_chip, skip)
    total[name] = sum(parts.values()) / len(pixels)
    print(f"  {name:<36}{total[name]:>8.1f}")
first, *_, last = total.values()
print(f"  The efficient design uses {first / last:.1f} times less energy.\n")

print("Where the efficient design's energy goes:")
for name, value in parts.items():
    print(f"  {name:<16}{100 * value / sum(parts.values()):>5.1f}%")

print(f"\nOn-chip memory needed: {reader.memory_bytes / 1024:.0f} KB")
print(f"Multiplications skipped because of zeros: "
      f"{100 * r.zero_multiplications / r.multiplications:.0f}%")
print(f"Speed at {CLOCK_MHZ} MHz: "
      f"{len(pixels) / (r.total_ticks / (CLOCK_MHZ * 1e6)):,.0f} images per second")

# The small 4x4 chip in hardware/ gets one picture at a time.
small = compile_model(layers, examples, grid_size=4, one_at_a_time=True)
before = compile_model(layers, examples, grid_size=4)
small_scores, now = small.run(pixels)
_, old = before.run(pixels[:1])  # one picture, and three empty places
best = np.sort(small_scores, axis=1)
sure = best[:, -1] - best[:, -2] >= int(saved["unsure"])
right = small_scores.argmax(axis=1) == labels
print("\nThe small chip, one picture at a time:")
print(f"  Same scores as above: {'yes' if np.array_equal(small_scores, scores) else 'NO'}")
print(f"  It answers {100 * sure.mean():.1f}% of the pictures, and says \"?\" for the rest")
print(f"  Accuracy when it answers: {100 * right[sure].mean():.2f}%"
      f"  ({(~right[sure]).sum()} mistakes instead of {(~right).sum()})")
for name, report, memory, count in (("Normal multiplying", old, before.memory_bytes, 1),
                                    ("With the ONE command", now, small.memory_bytes, len(pixels))):
    energy = sum(energy_nj(report, memory, 0).values()) / count
    moved = (report.bytes_loaded + report.bytes_saved) / count / 1024
    print(f"  {name:<22}{moved:>6.0f} KB moved, {energy:>6.0f} nJ (without the picture arriving)")
