"""The simulated chip writes several short stories at once.

    python write_stories.py
    python write_stories.py "Lily found a magic drum"
"""
import sys
import time
from dataclasses import fields
from pathlib import Path

import numpy as np

from chip import Report, energy_nj
from chip.language import StoryChip, normal_scores
from stories.files import END, START, WordPieces, load_model
from stories.quality import choose

STORIES = 16        # stories at once: 16 or 32 (32 needs a bigger grid)
LENGTH = 120        # word pieces per story, including your opening (up to 256)
CLOCK_MHZ = 500
OUTSIDE_SPEED = 16  # bytes per tick: 8 GB per second at 500 MHz
OUTPUT = Path(__file__).parent / "stories.txt"


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    opening = " ".join(sys.argv[1:]) or "Once upon a time"
    pieces = WordPieces()
    prompt = pieces.encode(opening)
    if len(prompt) >= LENGTH:
        raise SystemExit("That opening is too long.")

    model = load_model()
    chip = StoryChip(model, grid_size=STORIES, outside_bytes_per_tick=OUTSIDE_SPEED)
    n = chip.n
    rng = np.random.default_rng(0)
    tokens = np.zeros((n, LENGTH), dtype=int)
    tokens[:, :len(prompt)] = prompt
    best, reports, shown = [], [], ""

    print(f"Story 1 of {n}, as the chip writes it:\n")
    begin = time.perf_counter()
    for position in range(LENGTH - 1):
        (words, scores), report = chip.step(tokens[:, position], position)
        reports.append(report)
        best.append(words[:, 0])
        if position + 1 >= len(prompt):
            for story in range(n):
                tokens[story, position + 1] = choose(words[story], scores[story], rng)
        ended = np.flatnonzero(np.isin(tokens[0, 1:position + 2], (START, END)))
        text = pieces.decode(tokens[0, :ended[0] + 1 if len(ended) else position + 2])
        if text.startswith(shown):
            print(text[len(shown):], end="", flush=True)
            shown = text
    seconds = time.perf_counter() - begin

    stories = []
    for row in tokens:
        ended = np.flatnonzero(np.isin(row[1:], (START, END)))
        stories.append(pieces.decode(row[:ended[0] + 1] if len(ended) else row))
    OUTPUT.write_text("\n\n".join(f"Story {i}\n{s}" for i, s in enumerate(stories, 1)),
                      encoding="utf-8")
    print(f"\n\nAll {n} stories are in {OUTPUT.name}. Simulating took {seconds:.0f} seconds.\n")

    # Give a normal computer the same text and see if it would pick the same words.
    normal = normal_scores(model, tokens[:, :-1]).argmax(axis=2)
    same = 100 * (normal == np.stack(best, axis=1)).mean()
    print(f"Same favourite next word as a normal computer: {same:.1f}% of the time")

    r = Report(n, *(sum(getattr(x, f.name) for x in reports) for f in fields(Report)[1:]))
    made = n * len(reports)
    rate = made / (r.total_ticks / (CLOCK_MHZ * 1e6))
    print(f"\nEstimates for a real chip at {CLOCK_MHZ} MHz:")
    print(f"  Speed: {rate:,.0f} word pieces per second ({rate / n:,.0f} for each story)")
    print(f"  Time spent waiting for memory: {100 * r.waiting_ticks / r.total_ticks:.0f}%")
    print(f"  On-chip memory:  {chip.on_chip_bytes / 1024:,.0f} KB")
    print(f"  Outside memory:  {(chip.memory_bytes - chip.on_chip_bytes) / 2**20:,.0f} MB")
    parts = energy_nj(r, chip.on_chip_bytes, made * chip.dim * 4)
    parts["words arriving"] = parts.pop("images arriving")
    total = sum(parts.values())
    print(f"  Energy: {total / made / 1000:,.0f} microjoules per word piece")
    for name, value in sorted(parts.items(), key=lambda item: -item[1]):
        print(f"    {name:<16}{100 * value / total:>5.1f}%")
