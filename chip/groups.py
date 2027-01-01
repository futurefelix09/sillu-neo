"""The dictionary of the story writer in groups, like a library with shelves.

To pick the next word, a language model usually scores every word that it knows. That was 40% of
all numbers that came from the big RAM. But words that fit at the same moments can stand together
in groups of 64. Then the chip first asks a guide, with one row of weights for each group: how good
may the best word of this group be now? It only scores the words of promising groups.

    always      groups with the most usual words. They are scored every time
    margin      a group is promising if the guide gives it at most so much less than the best one

If too many groups are promising, the margin shrinks. Searching in groups is a well-known idea; here
the guide is trained with moments from real stories (train_groups.py).
"""
import numpy as np

GROUP = 64


def _chances(scores, step):
    p = np.exp((scores - scores.max(axis=1, keepdims=True)) * step)
    return p / p.sum(axis=1, keepdims=True)


def make_groups(words, moments, step, always=4, rounds=15, seed=0):
    """words: whole weights, a row for each word. moments: what they were multiplied by in stories.
    step: what one step of a score is worth, divided by the heat. Returns a dictionary for StoryWriter."""
    words, moments = words.astype(np.float32), moments.astype(np.float32)
    count, dim = words.shape
    use = np.zeros(count)
    for i in range(0, len(moments), 800):
        use += _chances(moments[i:i + 800] @ words.T, step).sum(axis=0)
    always = min(always, count // GROUP)
    first = np.argsort(-use, kind="stable")[:GROUP * always]
    rest = np.setdiff1d(np.arange(count), first)
    groups = [first[i:i + GROUP] for i in range(0, len(first), GROUP)]
    if len(rest):
        # Two words are alike if their scores are alike at the moments that really happen.
        size, turn = np.linalg.eigh(moments.T @ moments / len(moments))
        points = (words[rest] @ (turn * np.sqrt(np.maximum(size, size.max() * 1e-3)))).astype(np.float32)
        many = -(-len(rest) // GROUP)
        middles = points[np.random.default_rng(seed).choice(len(points), many, replace=False)]
        for _ in range(rounds):
            far = (points**2).sum(axis=1)[:, None] - 2 * points @ middles.T + (middles**2).sum(axis=1)
            # Words with the most to lose choose first. A full group takes no more.
            order, near = np.argsort(far, axis=1), np.sort(far, axis=1)
            room, home = np.full(many, GROUP), np.zeros(len(points), np.int64)
            room[-1] -= many * GROUP - len(points)          # only the last group may have empty places
            for i in np.argsort(near[:, 0] - near[:, min(8, many - 1)], kind="stable"):
                home[i] = next(k for k in order[i] if room[k])
                room[home[i]] -= 1
            middles = np.stack([points[home == k].mean(axis=0) if (home == k).any() else middles[k] for k in range(many)])
        groups += [rest[home == k] for k in range(many)]
    # The guide learns the best score of each group.
    best = np.concatenate([np.stack([s[:, g].max(axis=1) for g in groups], axis=1) for s in
                           (moments[i:i + 800] @ words.T for i in range(0, len(moments), 800))])
    usual, middle = moments.mean(axis=0), best.mean(axis=0)
    x = (moments - usual).astype(float)
    guide = np.linalg.solve(x.T @ x + 100 * len(x) * np.eye(dim), x.T @ (best - middle)).T
    worth = np.abs(guide).max() / 127 or 1.0                # one step of the guide, in steps of a score
    return dict(order=np.concatenate(groups), guide=np.rint(guide / worth).astype(np.int8),
                biases=np.rint((middle - guide @ usual) / worth).astype(np.int32), worth=float(worth), always=always)


def promising(points, always, margin, most):
    """points: what the guide says, a row for each story that needs a word now. Returns the numbers of
    the groups to look in, at most so many. hardware/storyteller.py does the same."""
    points = np.atleast_2d(points)
    top = points[:, always:].max(axis=1, initial=-2**31)
    while True:
        wanted = (points >= (top - margin)[:, None]).any(axis=0)
        wanted[:always] = True
        if wanted.sum() <= most:
            return np.flatnonzero(wanted)
        margin -= (margin >> 2) + 1
