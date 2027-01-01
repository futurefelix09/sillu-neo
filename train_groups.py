"""Sorts the dictionary of the story writer into groups, and trains the guide that says where to look
(chip/groups.py). It needs about two minutes, and saves stories/groups.npz.

    python train_groups.py           train with all openings below
    python train_groups.py check     train with two thirds of them, and test with the others
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # we run 3 jobs at once

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from chip.groups import GROUP, make_groups, promising
from chip.writer import MOST_GROUPS, StoryWriter
from stories.files import GROUPS, WordPieces, load_model
from stories.quality import TEMPERATURE, choose, test_stories

OPENINGS = (
    "Lily found a magic drum|The sun was hot|Sara and Ben went to the park|Once there was a big bear|A boy had a boat|"
    "Mom made a cake|The cat saw a fish|It was raining|Max the dog liked to run|In a small house|A little bird could not fly|"
    "Grandma told a story",
    "One night the moon|Anna lost her doll|The farmer had a cow|Jack wanted to be brave|There was a tree|Two friends played|"
    "The train was late|Sam saw a monster|A girl named Sue|On a cold day|The king was angry|Mia and her brother",
    "A frog sat on a rock|Timmy was sick|The truck was red|Once upon a time there was a queen|Ben found a box|At the beach|"
    "The teacher said|A tiny ant|Molly liked flowers|The boy was scared|Dad fixed the car|Bob and Jill")
TIMES, LENGTH = 3, 100                      # stories for each opening, and word pieces in each
MARGIN = 7                                  # a group is out if its best word is e^7 times less likely


def moments(part):
    """Writes stories. Returns what the last layer was multiplied by, for every word of them."""
    model, rng, pieces = load_model(), np.random.default_rng(100 + part), WordPieces()
    writer = StoryWriter(model, test_stories(model)[8:])
    arrow, last, found = writer._arrow, [None], []

    def watch(x):
        last[0] = arrow(x)
        return last[0]
    writer._arrow = watch
    for opening in OPENINGS[part].split("|") * TIMES:
        read, words = writer.story(), pieces.encode(opening)
        for position in range(LENGTH):
            scores = read(words[position])
            found.append(last[0][0].astype(np.int16))
            if position + 1 == len(words):
                best = np.argsort(-scores)[:200]
                word = int(writer.known[choose(best, scores[best] * writer.word_step, rng)])
                if word <= 2:
                    break
                words.append(word)
    return np.stack(found), writer.words, writer.word_step


def check(groups, words, step, moments):
    """How often is the favourite found, and how much of the chance of the best 8 is lost?"""
    dictionary, looked, found, lost = words[groups["order"]].astype(np.float32), [], [], []
    guides = moments.astype(np.int64) @ groups["guide"].T.astype(np.int64) + groups["biases"]
    margin = round(MARGIN * TEMPERATURE / (step * groups["worth"]))
    for u, guide in zip(moments, guides):
        scores = dictionary @ u.astype(np.float32)
        best = np.argsort(-scores)[:8]
        chance = np.exp((scores[best] - scores[best[0]]) * step / TEMPERATURE)
        chosen = promising(guide, groups["always"], margin, MOST_GROUPS)
        seen = np.isin(best // GROUP, chosen)
        looked.append(len(chosen))
        found.append(seen[0])
        lost.append((chance * ~seen).sum() / chance.sum())
    print(f"{len(moments):,} new moments: looks in {np.mean(looked):.1f} of {len(groups['guide'])} groups (at most {max(looked)}), "
          f"finds the favourite {100 * np.mean(found):.2f}%, loses {100 * np.mean(lost):.3f}% of the chance")


if __name__ == "__main__":
    test_stories(load_model())              # made once, before the workers start
    with ProcessPoolExecutor(3) as pool:
        parts = list(pool.map(moments, range(3)))
    (_, words, step), many = parts[0], [p[0] for p in parts]
    if "check" in sys.argv[1:]:
        for test in range(3):
            check(make_groups(words, np.concatenate([m for i, m in enumerate(many) if i != test]), step / TEMPERATURE),
                  words, step, many[test])
    else:
        np.savez_compressed(GROUPS, **make_groups(words, np.concatenate(many), step / TEMPERATURE))
        print("Saved to", GROUPS)
