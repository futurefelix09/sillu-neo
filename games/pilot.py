"""The AI pilot of SILLU RUN: a tiny AI model that sees what is ahead and chooses a lane,
or a jump. It runs on the chip's AI engine for every picture.

    python -m games.pilot      train it again (about a minute)

It learns from a careful teacher that looks three rows ahead.
"""
from pathlib import Path

import numpy as np

from chip import compile_model
from digits.model import train

FILE = Path(__file__).parent / "pilot.npz"
EMPTY, RING, LOW, TALL = range(4)
PLAYER, SPACE, SLOW, FAST = 21299, 9 * 4096, 1229, 2253
INPUTS, HIDDEN, ANSWERS = 48, 32, 4


def situations(count, rng):
    """Random moments of the game: things ahead, distance, speed, lane, on the ground."""
    things = rng.choice(4, (count, 3, 3), p=(0.3, 0.15, 0.2, 0.35))
    safe = rng.integers(0, 3, (count, 3))
    easy = rng.choice(3, (count, 3), p=(0.4, 0.4, 0.2))
    things[np.arange(count)[:, None], np.arange(3), safe] = easy
    return (things, rng.integers(1, SPACE + 1, count), rng.integers(SLOW, FAST + 1, count),
            rng.integers(0, 3, count), rng.random(count) < 0.8)


def see(things, away, speed, lane, ground):
    """What the AI sees: 48 numbers, each 0 or 127. The game does the same."""
    kinds = np.stack([things == k for k in (RING, LOW, TALL)], axis=3).reshape(len(things), 27)
    far = away[:, None] > np.arange(1, 13) * 2560
    fast = speed[:, None] > SLOW + np.arange(4) * 256
    where = lane[:, None] == np.arange(3)
    return np.concatenate([kinds, far, fast, where, ground[:, None], np.zeros((len(things), 1), bool)],
                          axis=1).astype(np.int8) * 127


def teacher(things, away, speed, lane, ground):
    """The best choice: 0 to 2 for a lane, 3 for a jump."""
    worth = np.array([0.0, 3.0, -1.0, -1000.0])[things]
    moves = abs(np.arange(3)[:, None] - np.arange(3)) * 0.4 + 0.0
    after = worth[:, 2]                                      # best result from each lane on
    for row in (1, 0):
        after = worth[:, row] + (after[:, None] - moves).max(axis=2)
    first = after - moves[lane]
    first -= 0.01 * abs(np.arange(3) - lane[:, None])        # if equal, stay
    choice = first.argmax(axis=1)
    frames = away / speed                                    # pictures until the next row
    # Too late to change lanes: it takes 6 pictures for each.
    late = frames < 6 * abs(choice - lane)
    choice = np.where(late, lane, choice)
    here = things[np.arange(len(things)), 0, lane]
    jump = (here == LOW) & (choice == lane) & ground & (frames >= 5) & (frames <= 10.5)
    return np.where(jump, 3, choice)


def make():
    rng = np.random.default_rng(0)
    steps = 6000

    def batches():
        for _ in range(steps):
            moment = situations(256, rng)
            yield see(*moment), teacher(*moment)
    layers = train([INPUTS, HIDDEN, ANSWERS], batches(), steps, rng)
    test = situations(20000, np.random.default_rng(1))
    model = translate(layers)
    right = (model.run(see(*test))[0].argmax(axis=1) == teacher(*test)).mean()
    print(f"It agrees with its teacher in {100 * right:.1f}% of new situations")
    np.savez(FILE, w1=layers[0][0], b1=layers[0][1], w2=layers[1][0], b2=layers[1][1])
    print("Saved to", FILE)


def translate(layers):
    examples = see(*situations(1000, np.random.default_rng(2)))
    return compile_model(layers, examples, grid_size=4, one_at_a_time=True)


def load():
    saved = np.load(FILE)
    return translate([(saved["w1"], saved["b1"]), (saved["w2"], saved["b2"])])


if __name__ == "__main__":
    make()
