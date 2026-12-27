"""Improves the story chip one change at a time, and measures each change.

Every design reads the same test stories. "Right word" is the average chance
the chip gave to the word that really came next, so higher is better.
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # we run 3 designs at once

from concurrent.futures import ProcessPoolExecutor
from dataclasses import fields

import numpy as np

from chip import Report, energy_nj
from chip.language import StoryChip, normal_scores
from stories.files import load_model
from stories.quality import compare, test_stories

CLOCK_MHZ = 500
DESIGNS = [  # name, stories at once, settings
    ("Step 6 chip", 16, dict(small_words=False, best_only=False)),
    ("+ 4-bit word table", 16, dict(small_words=True, best_only=False)),
    ("+ keep only best words", 16, dict(small_words=True, best_only=True)),
    ("+ 32 stories at once", 32, dict(small_words=True, best_only=True)),
]


def try_design(design):
    name, stories, settings = design
    model = load_model()
    tokens = test_stories(model)
    chip = StoryChip(model, grid_size=stories, **settings)
    batch = np.tile(tokens, (stories // len(tokens), 1))
    answers, reports = [], []
    for position in range(tokens.shape[1] - 1):
        answer, report = chip.step(batch[:, position], position)
        answers.append(answer[0][:16, 0] if settings["best_only"] else answer)
        reports.append(report)
    answers = np.stack(answers, axis=1)

    chance = None
    favourite = answers
    if not settings["best_only"]:
        chance, _ = compare(answers, answers, tokens)
        favourite = answers.argmax(axis=2)
    r = Report(stories, *(sum(getattr(x, f.name) for x in reports)
                          for f in fields(Report)[1:]))
    made = stories * len(reports)
    parts = energy_nj(r, chip.on_chip_bytes, made * chip.dim * 4)
    return dict(name=name, chance=chance, favourite=favourite,
                rate=made / (r.total_ticks / (CLOCK_MHZ * 1e6)), stories=stories,
                waiting=100 * r.waiting_ticks / r.total_ticks,
                outside=r.outside_bytes / made / 1024,
                energy=sum(parts.values()) / made / 1000,
                share=100 * parts["outside memory"] / sum(parts.values()),
                on_chip=chip.on_chip_bytes / 1024)


if __name__ == "__main__":
    model = load_model()
    tokens = test_stories(model)
    with ProcessPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(try_design, DESIGNS))
    normal = normal_scores(model, tokens[:, :-1])
    print(f"Normal computer: right word {compare(normal, normal, tokens)[0]:.1f}%\n")
    normal = normal.argmax(axis=2)

    print("Per word piece. Speed and energy are estimates.\n")
    print(f"{'Design':<24}{'Right word':>11}{'Same pick':>11}{'Fetched':>10}"
          f"{'Energy':>9}{'Words/s':>9}{'Each story':>12}{'Waiting':>9}{'On chip':>9}")
    chance = None
    for r in results:
        chance = r["chance"] or chance  # later designs use the same weights
        print(f"{r['name']:<24}{chance:>10.1f}%{100 * (r['favourite'] == normal).mean():>10.1f}%"
              f"{r['outside']:>7.0f} KB{r['energy']:>6.0f} uJ{r['rate']:>9,.0f}"
              f"{r['rate'] / r['stories']:>12,.0f}{r['waiting']:>8.0f}%{r['on_chip']:>6.0f} KB")
    second = results[1]["favourite"]
    same = all((r["favourite"] == second).all() for r in results[2:])
    print("\nThe last three designs pick exactly the same words:", "yes" if same else "NO")
    first, last = results[0], results[-1]
    print(f"Energy saved: {100 * (1 - results[2]['energy'] / first['energy']):.0f}% with 16 stories, "
          f"{100 * (1 - last['energy'] / first['energy']):.0f}% with 32")
