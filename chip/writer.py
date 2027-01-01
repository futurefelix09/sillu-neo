"""Turns a small Llama-style language model into whole numbers and a program for Sillu Neo.

The model stays in the big RAM. For each word the AI engine looks back at the story and guesses
the next word, and the processor only picks one. Three things make that quick:

    the weights flow past    a FLOW multiplies them as they arrive, so they need no room on the chip
    the story stays inside   what the chip remembers of each word is stored like weights, next to
                             the ring of the FLOW. So the same 64 multipliers look back at it
    only words that count    the model never saw many of its words in training. Their numbers are
                             all alike, so nobody needs their scores
    words in groups          a guide says which groups of words are promising now, and only their
                             scores are counted (see groups.py)

StoryWriter.scores() does only the arithmetic, for many stories at once. step() runs the program
in the simulated engine. Both must give exactly the same.
"""
from dataclasses import fields, replace

import numpy as np

from . import helper
from .engine import Engine, assemble
from .flow import BLOCK, RING, flow_bytes
from .groups import GROUP, promising
from .helper import KEPT, STORY, byte, fitting, glow, one_over, shares, shrink, turn
from .language import turning_table
from .ram import PIECE

X = 12                         # x is counted in steps of 1 / 2^12
ARROW = 128                    # NORM makes arrows of this length
EXTRA = 4                      # more bits for numbers that will be turned
ANGLE = 14                     # cos and sin are counted in steps of 1 / 2^14
MOST_GROUPS = 96               # of words, for all stories together
GLOW_STEP = 11                 # and the numbers of GLOW in steps of 1 / 2^11


def _up(value, step):
    return -(-value // step) * step


def _scale(value):
    """value as (m, s): m / 2^s, with m of 16 bits."""
    s = 15 - int(np.floor(np.log2(value)))
    m = int(round(value * 2.0**s))
    if m == 2**16:
        m, s = 2**15, s - 1
    if not 0 <= s < 48:
        raise ValueError(f"the scale {value} is not possible")
    return m, s


def _whole(weights):
    """8-bit weights, and how much one step is worth."""
    step = float(np.abs(weights).max()) / 127 or 1.0
    return np.rint(weights / step).astype(np.int8), step


def words_that_count(words):
    """Numbers of the words that the model saw in training. The others are all alike."""
    middle = np.median(words, axis=0)
    away = np.linalg.norm(words - middle, axis=1)
    alike = away <= 0.03 * np.linalg.norm(middle)
    if alike.mean() < 0.5:
        return np.arange(len(words))
    return np.flatnonzero(~alike)


class StoryWriter:
    """model: a LanguageModel. examples: stories (rows of word numbers), to see how big the
    numbers get. all_words: also give scores to words that the model never saw. groups: from
    make_groups(), and then "margin" says how many of them are promising."""

    together, in_ram = 16, True             # it only runs on Sillu Neo at its full size

    def __init__(self, model, examples, all_words=False, groups=None):
        self.groups, self.margin = groups, 0
        self.dim, self.heads = model.words.shape[1], model.heads
        self.head = self.dim // self.heads
        self.hidden = len(model.layers[0]["w1"])
        self.max_words = min(model.max_words, STORY)
        if self.dim % 16 or self.head % 16 or self.hidden % 16:
            raise ValueError("the model's sizes must be multiples of 16")
        self.known = np.arange(len(model.words)) if all_words else words_that_count(model.words)
        if groups:
            if sorted(groups["order"]) != list(range(len(self.known))):
                raise ValueError("these groups belong to another model")
            self.known = self.known[groups["order"]]
        self.numbers = np.rint(model.words * 2**X).astype(np.int16)                 # each word as x
        self.angles = np.rint(turning_table(self.head, self.max_words) * 2**ANGLE).astype(np.int16)

        # Whole weights. The numbers they are multiplied by come from a FIT: x / its length * 128,
        # so x / its usual size is 1 / unit of that.
        unit = self.dim**0.5 / ARROW
        self.layers = []
        for layer in model.layers:
            n1, n2 = layer["norm1"], layer["norm2"]
            parts = {name: _whole(layer[name] * gain) for name, gain in
                     (("wq", n1), ("wk", n1), ("wv", n1), ("wo", 1), ("w1", n2), ("w3", n2), ("w2", 1))}
            self.layers.append({"weights": {k: w for k, (w, _) in parts.items()},
                                "steps": {k: s * (unit if k not in ("wo", "w2") else 1) for k, (_, s) in parts.items()}})
        self.words, self.word_step = _whole(model.words[self.known] * model.norm)
        self.word_step *= unit
        self._measure(np.asarray(examples))

    def _measure(self, examples):
        """Choose the scales, one layer after the other, by looking at what comes out."""
        for layer in self.layers:
            layer["scales"] = None
        self.scores(examples)

    def _choose(self, layer, qkv):
        """The scales up to the shares."""
        steps, scales = layer["steps"], {}
        most = {}
        for name, numbers in qkv.items():
            most[name] = np.abs(numbers).max() / 127 if name == "wv" else self._turned(numbers).max() / 127
            scales[name] = _scale(1 / most[name] * (1 if name == "wv" else 2**EXTRA))
        # A score is query * key, in steps of these two. 64 steps of SHARES halve a share.
        worth = steps["wq"] * most["wq"] * steps["wk"] * most["wk"] / self.head**0.5
        scales["shares"] = _scale(worth * np.log2(np.e) * 64)
        layer["value_step"] = steps["wv"] * most["wv"]
        return scales

    def _turned(self, numbers):
        pairs = numbers.reshape(*numbers.shape[:2], -1, 2)
        return np.sqrt((pairs.astype(float)**2).sum(axis=-1)) * 0.98

    @staticmethod
    def _multiply(numbers, weights):
        """Exact, because nothing gets past 2^24."""
        return np.rint(numbers.astype(np.float32) @ weights.T.astype(np.float32)).astype(np.int64)

    def _arrow(self, x):
        flat = x.reshape(-1, self.dim)
        ratio = np.array([one_over((one * one).sum(), True) for one in flat]).reshape(*x.shape[:-1], 2)
        return byte(shrink(x * ratio[..., :1], 31 - ratio[..., 1:]))

    def _grow(self, x, numbers, scale, more=0):
        m, s = scale
        return np.clip(x + shrink(numbers * m, s - more), -helper.WIDE - 1, helper.WIDE)

    def scores(self, stories):
        """stories: rows of word numbers. Returns whole scores for the known words, after each word."""
        stories = np.asarray(stories)
        rows, words = stories.shape
        x = self.numbers[stories].astype(np.int64)
        angles = np.repeat(self.angles[:words].astype(np.int64)[None, :, None], self.heads, axis=2)

        def split(numbers):
            return numbers.reshape(rows, words, self.heads, self.head)

        for layer in self.layers:
            w, scales = layer["weights"], layer["scales"]
            u = self._arrow(x)
            totals = {name: self._multiply(u, w[name]) for name in ("wq", "wk", "wv")}
            if scales is None:
                scales = self._choose(layer, totals)
            sized = {name: shrink(t * scales[name][0], scales[name][1]) for name, t in totals.items()}
            query, key = (turn(split(sized[name]), angles, ANGLE + EXTRA) for name in ("wq", "wk"))
            value = split(byte(sized["wv"]))
            seen = np.zeros((rows, words, self.heads, self.head), dtype=np.int64)
            for now in range(words):
                match = np.einsum("rhd,rphd->rhp", query[:, now], key[:, :now + 1])
                share, total = shares(match, *scales["shares"])
                mixed = np.einsum("rhp,rphd->rhd", share, value[:, :now + 1])
                ratio = np.array([one_over(t, False) for t in total.reshape(-1)]).reshape(*total.shape, 2)
                seen[:, now] = byte(shrink(mixed * ratio[..., :1], 31 - ratio[..., 1:] - 1))
            back = self._multiply(seen.reshape(rows, words, -1), w["wo"])
            if "back" not in scales:
                scales["back"] = _scale(layer["steps"]["wo"] * layer["value_step"] / 2 * 2**X)
            x = self._grow(x, back, scales["back"])

            u = self._arrow(x)
            gate, wide = self._multiply(u, w["w1"]), self._multiply(u, w["w3"])
            if "glow" not in scales:
                scales["glow"] = _scale(layer["steps"]["w1"] * 2**GLOW_STEP)
            gate = glow(shrink(gate * scales["glow"][0], scales["glow"][1]))
            if "gate" not in scales:        # usual numbers keep enough bits, and the biggest fit
                size = np.quantile(np.abs(gate * wide).max(axis=-1), 0.05)
                scales["gate"] = 1, max(int(np.log2(size)) - 12, 0)
                worth = layer["steps"]["w3"] / 2**GLOW_STEP * 2.0 ** scales["gate"][1]
                scales["forward"] = _scale(layer["steps"]["w2"] * worth * 2**X)
            product = shrink(gate * wide, scales["gate"][1])
            less = fitting(product)[..., None]
            x = self._grow(x, self._multiply(byte(shrink(product, less)), w["w2"]), scales["forward"], less)
            layer["scales"] = scales
        return self._multiply(self._arrow(x), self.words)

    def story(self):
        """A new story for the arithmetic only: a function that takes the next word and gives all scores.
        Afterwards its "guide" is what the guide says about each group."""
        words, keys, values = 0, [], []

        def read(word):
            nonlocal words
            x = self.numbers[word].astype(np.int64)
            angles = np.tile(self.angles[words].astype(np.int64), self.heads)
            for i, layer in enumerate(self.layers):
                w, scales = layer["weights"], layer["scales"]
                u = self._arrow(x[None])[0]
                sized = {name: shrink(self._multiply(u, w[name]) * scales[name][0], scales[name][1]) for name in ("wq", "wk", "wv")}
                query, key = (turn(sized[name], angles, ANGLE + EXTRA).reshape(self.heads, -1) for name in ("wq", "wk"))
                if words == 0:
                    keys.append(np.zeros((self.heads, self.max_words, self.head), np.int64))
                    values.append(np.zeros((self.heads, self.max_words, self.head), np.int64))
                keys[i][:, words], values[i][:, words] = key, byte(sized["wv"]).reshape(self.heads, -1)
                share, total = shares(np.einsum("hd,hpd->hp", query, keys[i][:, :words + 1]), *scales["shares"])
                mixed = np.einsum("hp,hpd->hd", share, values[i][:, :words + 1])
                ratio = np.array([one_over(t, False) for t in total])
                seen = byte(shrink(mixed * ratio[:, :1], 30 - ratio[:, 1:]))
                x = self._grow(x, self._multiply(seen.reshape(-1), w["wo"]), scales["back"])
                u = self._arrow(x[None])[0]
                gate = glow(shrink(self._multiply(u, w["w1"]) * scales["glow"][0], scales["glow"][1]))
                product = shrink(gate * self._multiply(u, w["w3"]), scales["gate"][1])
                less = fitting(product)
                x = self._grow(x, self._multiply(byte(shrink(product, less)), w["w2"]), scales["forward"], less)
            words += 1
            last = self._arrow(x[None])[0]
            if self.groups:
                read.guide = self._multiply(last, self.groups["guide"]) + self.groups["biases"]
            return self._multiply(last, self.words)
        return read

    def best(self, scores, guides, most=MOST_GROUPS):
        """scores, guides: a row for each story that needs a word now. Returns for each of them (its
        best next words as places in "known", their scores), from the promising groups of all."""
        if self.groups:
            places = (promising(guides, self.groups["always"], self.margin, most)[:, None] * GROUP + np.arange(GROUP)).reshape(-1)
            places = places[places < len(self.known)]
        else:
            places = np.arange(len(self.known))
        orders = [np.argsort(-row[places], kind="stable")[:KEPT] for row in scores]
        return [(places[o], row[places][o]) for o, row in zip(orders, scores)]

    def real_scores(self, whole, vocabulary=None):
        """The same as decimals. vocabulary: for so many words, those that do not count get -100."""
        scores = whole * self.word_step
        if vocabulary is None:
            return scores
        result = np.full((*scores.shape[:-1], vocabulary), -100.0)
        result[..., self.known] = scores
        return result

    def load(self, ram, ram_at=0, weight_bytes=1 << 20, memory_bytes=65536, teams=1):
        """Put the model in the RAM and write the program. After that, step() can be used.
        teams: 4 to write four stories at the same time. The program is the same."""
        dim, heads, head, hidden = self.dim, self.heads, self.head, self.hidden
        if ram_at % PIECE:
            raise ValueError("the model must start at a whole piece of the RAM")
        at = ram_at
        text = []

        def store(numbers):
            """In the RAM. Returns which piece it starts at."""
            nonlocal at
            numbers = np.frombuffer(numbers, np.uint8)
            ram.write(at, numbers)
            place, at = at, at + _up(len(numbers), PIECE)
            return place

        def flow(weights, low=0, biases=0):
            """Weights for a FLOW: a row for each answer. low: for answers that are not real."""
            answers, extra = len(weights), -len(weights) % BLOCK
            biases = np.pad(np.zeros(answers, np.int64) + biases, (0, extra), constant_values=low)
            return store(flow_bytes(np.pad(weights, ((0, extra), (0, 0))).T, biases, 0)) // PIECE, answers + extra

        # The memory with numbers. Everything has its own place.
        used = 0

        def reserve(size):
            nonlocal used
            place, used = used, used + _up(size, 16)
            return place
        big, wide = _up(3 * dim, BLOCK), _up(2 * hidden, BLOCK)
        X_AT, ANGLES, BEST = reserve(4 * dim), reserve(2 * head), reserve(8 * KEPT)
        ARROWS, BYTES = reserve(dim), reserve(3 * dim)          # BYTES: queries, keys, values
        # Each head uses the same places, only moved a bit, so that one loop can do all heads.
        MATCH, SHARE, MIXED = (reserve(size + dim) for size in (4 * STORY, STORY, 4 * head))
        TOTALS = reserve(4 * max(big, wide, _up(dim, BLOCK)))
        FORWARD = reserve(hidden)
        together = min(_up(len(self.known), BLOCK), 24 * BLOCK)
        if self.groups:                     # room for the guide, and for the groups it likes
            many = len(self.groups["guide"])
            self.most_groups = min(many, MOST_GROUPS)
            together = max(_up(many, BLOCK), self.most_groups * BLOCK)
        if used < TOTALS + 4 * together:
            reserve(TOTALS + 4 * together - used)
        if used > memory_bytes:
            raise ValueError(f"this model needs {used} bytes for numbers, there are {memory_bytes}")
        self.places = {"X": X_AT, "ANGLES": ANGLES, "BEST": BEST, "TOTALS": TOTALS}

        # The story lies behind the ring of the FLOWs: for each head its keys, then its values.
        key_bytes = 64 * (STORY // 16) * (1 + head // 4)
        value_bytes = 64 * (head // 16) * (1 + STORY // 4)
        story_at, room = 64 * RING, key_bytes + value_bytes
        need = story_at + len(self.layers) * heads * room
        if need > weight_bytes:
            raise ValueError(f"this story needs {need} bytes in the weights memory, there are {weight_bytes}")
        # The first row of each group must be 0, like biases: (first place, steps of rows, how many)
        self.empty = [(story_at + room * i + (key_bytes if v else 0), 64 * (1 + (STORY if v else head) // 4),
                       head // 16 if v else STORY // 16)
                      for i in range(len(self.layers) * heads) for v in (0, 1)]

        def do(job, count, r1, r2=None, r3=None, scale=None, flag="", heads=None):
            """One job. heads: do it so often, and move r1, r2 and r3 by these steps each time."""
            nonlocal text
            if scale:
                text.append(f"SCALE {scale[0]}, {scale[1]}")
            text += [f"SET r{i}, {r}" for i, r in ((1, r1), (2, r2), (3, r3)) if r is not None]
            command = f"VEC {job}, {count}{flag and ', ' + flag}"
            if not heads:
                text.append(command)
                return
            times, *steps = heads
            label = f"again{len(text)}"
            text += [f"SET r6, {times}", f"{label}:", command]
            text += [f"ADD r{i}, {step}" for i, step in enumerate(steps, 1) if step]
            text.append(f"LOOP r6, {label}")

        def go(place):                      # 24 bits. The highest bit looks like a minus sign
            return f"SET r0, {place - (place >> 23 << 24)}"

        def multiply(weights, inputs):
            piece, answers = flow(weights)
            text.extend([go(piece), f"SET r1, {inputs}", f"SET r3, {TOTALS}", f"FLOW 4, {weights.shape[1]}, {answers}"])

        def arrow():
            do("LENGTH", dim, X_AT)
            do("FIT", dim, X_AT, r3=ARROWS, scale=(0, 31), flag="ratio")

        for i, layer in enumerate(self.layers):
            w, scales = layer["weights"], layer["scales"]
            keys = story_at + i * heads * room
            values = keys + key_bytes
            text.append(f"# Layer {i + 1}: look back at the story")
            arrow()
            multiply(np.concatenate([w["wq"], w["wk"], w["wv"]]), ARROWS)
            do("WIDE", dim, TOTALS, r3=TOTALS, scale=scales["wq"])
            do("WIDE", dim, TOTALS + 4 * dim, r3=TOTALS + 4 * dim, scale=scales["wk"])
            do("FIT", dim, TOTALS + 8 * dim, r3=BYTES + 2 * dim, scale=scales["wv"])
            do("TURN", head, TOTALS, ANGLES, BYTES, (0, ANGLE + EXTRA), heads=(2 * heads, 4 * head, 0, head))
            do("KEY", head, BYTES + dim, keys, heads=(heads, head, room))
            do("VALUE", head, BYTES + 2 * dim, values, heads=(heads, head, room))
            # Each head compares its query with all keys, and mixes the values by their shares.
            text += [f"SET r1, {BYTES}", f"SET r2, {keys}", f"SET r3, {MATCH}", f"SET r6, {heads}", f"head{i}:",
                     f"SCORE 1, {head}, {STORY}, some_answers", f"ADD r1, {MATCH - BYTES}", f"ADD r3, {SHARE - MATCH - 4 * STORY}",
                     f"SCALE {scales['shares'][0]}, {scales['shares'][1]}", f"VEC SHARES, {STORY}",
                     f"ADD r1, {SHARE - MATCH}", f"ADD r2, {key_bytes}", f"ADD r3, {MIXED - SHARE}",
                     f"SCORE 1, {STORY}, {head}, some_inputs",
                     f"ADD r1, {MIXED - SHARE}", f"ADD r2, {value_bytes}", f"ADD r3, {BYTES - MIXED - 4 * head}",
                     "SCALE 0, 30", f"VEC FIT, {head}, ratio",
                     f"ADD r1, {BYTES - MIXED + head}", f"ADD r3, {MATCH - BYTES + head}", f"LOOP r6, head{i}"]
            multiply(w["wo"], BYTES)
            do("ADD", dim, TOTALS, r3=X_AT, scale=scales["back"])
            text.append(f"# Layer {i + 1}: think about this word")
            arrow()
            multiply(np.concatenate([w["w1"], w["w3"]]), ARROWS)
            do("GLOW", hidden, TOTALS, r3=TOTALS, scale=scales["glow"])
            do("GATE", hidden, TOTALS, TOTALS + 4 * hidden, TOTALS, scale=(0, scales["gate"][1]))
            do("FIT", hidden, TOTALS, r3=FORWARD, flag="fitting")
            multiply(w["w2"], FORWARD)
            do("ADD", dim, TOTALS, r3=X_AT, scale=scales["forward"], flag="fitting")

        text.append("# Score the next words, and keep the best")
        arrow()
        if self.groups:
            multiply_guide, answers = flow(self.groups["guide"], -2**30, self.groups["biases"])
            text += [go(multiply_guide), f"SET r1, {ARROWS}", f"SET r3, {TOTALS}", f"FLOW 4, {dim}, {answers}", "STOP"]
            # The second run: the processor writes which groups (r0), and where to begin.
            self.first_group = flow(self.words, -2**30)[0]
            self.group_pieces = (4 + dim) * BLOCK // PIECE
            if self.first_group + len(self.groups["guide"]) * self.group_pieces > 1 << 23:
                raise ValueError("the groups lie too far back in the RAM")
            text.append("groups:")
            for _ in range(self.most_groups):
                text += ["SET r0, 0", f"FLOW 4, {dim}, {GROUP}", f"ADD r3, {4 * GROUP}"]
            text += [f"SET r1, {TOTALS}", f"SET r3, {BEST}", f"VEC BEST, {GROUP}, first", "STOP"]
            self._finish(["SET r5, 0        # which word of the story: the processor changes this",
                          f"SET r1, {ARROWS}", f"SET r3, {TOTALS}", "SET r6, 1        # 2 for the second run",
                          "LOOP r6, groups"] + text, memory_bytes, teams, weight_bytes, ram, at)
            lines = len(self.program)
            self.groups_at, self.best_at = lines - 4 - 3 * self.most_groups, lines - 2
            return
        piece, answers = flow(self.words, -2**30)
        block = (4 + dim) * BLOCK // PIECE
        text.append(go(piece))
        whole, rest = divmod(answers, together)

        def some(count, flag=""):
            """Scores for the next so many words."""
            return [f"SET r1, {ARROWS}", f"SET r3, {TOTALS}", f"FLOW 4, {dim}, {count}", f"ADD r0, {block * (count // BLOCK)}",
                    f"SET r1, {TOTALS}", f"SET r3, {BEST}", f"VEC BEST, {count}{flag}"]
        text += some(together, ", first")
        if whole > 1:
            text += [f"SET r6, {whole - 1}", "words:", *some(together), "LOOP r6, words"]
        if rest:
            text += some(rest)
        self._finish(["SET r5, 0        # which word of the story: the processor changes this", *text, "STOP"],
                     memory_bytes, teams, weight_bytes, ram, at)

    def _finish(self, text, memory_bytes, teams, weight_bytes, ram, at):
        self.text = "\n".join(text)
        self.program = assemble(self.text, 16)
        self.ram, self.ram_end = ram, at
        self.machine = Engine(memory_bytes, np.zeros(teams * weight_bytes, np.uint8), 16, ram, teams)

    def look_in(self, groups):
        """Change the program for its second run: only these groups of words."""
        begin = self.groups_at + 3 * (self.most_groups - len(groups))
        self.program[3], self.program[4] = assemble(f"SET r6, 2\nLOOP r6, {begin}", 16)
        for i, group in enumerate(groups):
            self.program[begin + 3 * i] = assemble(f"SET r0, {self.first_group + int(group) * self.group_pieces}", 16)[0]
        self.program[self.best_at] = assemble(f"VEC BEST, {GROUP * len(groups)}, first", 16)[0]

    def step(self, word, position, picking=None):
        """One word in the simulated engine. Returns (its best next words, their whole scores, a Report).
        The words are places in "known". word: or a list with a word for each story. Then the best
        words and scores have a row for each story. picking: which stories need a next word (or all)."""
        together, words = np.ndim(word) > 0, np.atleast_1d(word)
        self.machine.working = len(words)
        self.program[0] = assemble(f"SET r5, {position}", 16)[0]
        starts = [t * self.machine.size for t in range(len(words))]
        for start, one in zip(starts, words):
            self.machine.write(start + self.places["X"], self.numbers[one].astype(np.int32))
            self.machine.write(start + self.places["ANGLES"], self.angles[position])
        report = self.machine.run(self.program)
        groups = None
        if self.groups:
            guides = [self.machine.read(start + self.places["TOTALS"], (len(self.groups["guide"]),))
                      for i, start in enumerate(starts) if picking is None or picking[i]]
            groups = promising(guides, self.groups["always"], self.margin, self.most_groups) if guides else []
            if guides:
                self.look_in(groups)
                more = self.machine.run(self.program)
                report = replace(report, **{f.name: getattr(report, f.name) + getattr(more, f.name) for f in fields(report)
                                            if f.name != "grid_size"})
                self.program[3] = assemble("SET r6, 1", 16)[0]
        best = np.stack([self.machine.read(start + self.places["BEST"], (2, KEPT)) for start in starts])
        if groups is not None and len(groups):      # places among these groups -> places among all words
            best[:, 1] = np.asarray(groups)[best[:, 1] // GROUP] * GROUP + best[:, 1] % GROUP
        if not together:
            best = best[0]
        return best[..., 1, :].copy(), best[..., 0, :].copy(), report
