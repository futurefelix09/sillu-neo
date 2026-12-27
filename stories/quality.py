"""Checks how good the chip's next-word guesses are.

The test stories are written by the original model on a normal computer, so no
chip design has an advantage.
"""
import numpy as np

from chip.language import normal_scores

from .files import FOLDER, WordPieces

TEMPERATURE = 0.8  # higher = more surprising stories
KEEP = 0.9         # ignore unlikely words outside the top 90%
OPENINGS = ["Once upon a time", "Tom had a red ball", "The little dog was sad",
            "One day, a girl named Mia"]


def choose(words, scores, rng):
    """Pick the next word piece, usually a likely one. Best scores come first."""
    chance = np.exp((scores - scores[0]) / TEMPERATURE)
    chance /= chance.sum()
    count = int(np.searchsorted(np.cumsum(chance), KEEP)) + 1
    return words[rng.choice(len(chance[:count]), p=chance[:count] / chance[:count].sum())]


def test_stories(model, stories=16, length=96):
    """Returns word pieces (stories x length). Written once, then reused."""
    path = FOLDER / "test_stories.npy"
    if path.exists():
        return np.load(path)
    print("Writing test stories on a normal computer (once)...")
    rng = np.random.default_rng(1)
    pieces = WordPieces()
    tokens = np.zeros((stories, length), dtype=int)
    prompts = [pieces.encode(OPENINGS[i % len(OPENINGS)]) for i in range(stories)]
    for position in range(1, length):
        scores = normal_scores(model, tokens[:, :position], last_only=True)[:, -1] \
            if position > 1 else None
        for i, prompt in enumerate(prompts):
            if position < len(prompt):
                tokens[i, position - 1:position + 1] = prompt[position - 1:position + 1]
            else:
                order = np.argsort(-scores[i])[:200]
                tokens[i, position] = choose(order, scores[i, order], rng)
    np.save(path, tokens)
    return tokens


def compare(scores, normal, tokens):
    """scores and normal: stories x words x vocabulary, for tokens[:, :-1].

    Returns (chance given to the word that really came next, same favourite),
    both in percent.
    """
    top = scores.max(axis=2, keepdims=True)
    total = np.log(np.exp(scores - top).sum(axis=2)) + top[..., 0]
    right = np.take_along_axis(scores, tokens[:, 1:, None], axis=2)[..., 0] - total
    same = scores.argmax(axis=2) == normal.argmax(axis=2)
    return 100 * float(np.exp(right.mean())), 100 * float(same.mean())
