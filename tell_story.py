"""Sillu Neo writes stories, all by itself: real circuits in the fast simulator, tick by tick.

    python tell_story.py
    python tell_story.py "Lily found a magic drum"
    python tell_story.py "Tom had a red ball" 7          7 is the luck: another number, another story
    python tell_story.py "Tom had" "Lily saw" "A dog"    up to four stories at the same time

The computer only turns your openings into numbers. The chip does the rest: it keeps the model with
15 million weights in its big RAM, thinks, picks each next word and sends the letters. For four
stories it brings the weights only once, and its four teams use them at the same time.
"""
import sys
import time

import numpy as np

from hardware.story_t2 import LAST_MARK, StoryT2
from stories.files import GROUPS, WordPieces, load_model
from stories.quality import test_stories

MOST = 120                                  # word pieces, up to 255


def letters():
    """The bytes of each word piece, as WordPieces.decode() makes them."""
    pieces = WordPieces()
    return pieces, [b"" if i <= LAST_MARK else bytes([i - 3]) if i < 259 else piece for i, piece in enumerate(pieces.pieces)]


def story_chip(**more):
    model = load_model()
    pieces, raw = letters()
    groups = {k: v if v.ndim else v.item() for k, v in np.load(GROUPS).items()}
    return StoryT2(model, raw, test_stories(model)[8:], **{"groups": groups, **more}), pieces


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    openings = [a for a in sys.argv[1:] if not a.isdigit()] or ["Once upon a time"]
    luck = next((int(a) for a in sys.argv[1:] if a.isdigit()), 1)
    if len(openings) > 4:
        sys.exit("The chip can write up to four stories at the same time.")
    chip, pieces = story_chip()
    numbers = [pieces.encode(o) for o in openings]
    lucks = [luck + i for i in range(len(openings))]
    alone = len(openings) == 1
    print(f"\n{openings[0]}" if alone else f"\nThe chip writes {len(openings)} stories at the same time...", end="", flush=True)

    def show(story, byte):
        if alone:
            sys.stdout.buffer.write(bytes([byte]))
            sys.stdout.buffer.flush()
    begin = time.perf_counter()
    texts, times = chip.tell_many(numbers, MOST, lucks, show)
    seconds = time.perf_counter() - begin
    if not alone:
        for opening, text in zip(openings, texts):
            print(f"\n\n* {opening}{text.decode('utf-8', 'replace')}", end="")
    python, words, _ = chip.tell_many_in_python(numbers, MOST, lucks)
    rate = sum(len(w) - 1 for w in words) / (times[-1] / chip.mhz / 1e6)
    print(f"\n\nThe simulator needed {seconds:.0f} seconds. A real chip at {chip.mhz} MHz would write "
          f"about {rate:.0f} word pieces per second (estimate).")
    if python != texts:
        sys.exit("The chip and Python do not agree!")
    print("The Python version writes exactly the same.")
