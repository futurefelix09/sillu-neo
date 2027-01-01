"""Sillu Neo writes stories: the whole chip, with a language model in its big RAM.

    teller = StoryT2(model, pieces, examples)
    teller.tell(opening)                    the chip writes, in the fast simulator
    teller.tell_many([opening, other])      up to four stories at the same time
    teller.tell_in_python(...)              what it should write, from the Python version
"""
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from chip.engine import encode
from chip.helper import FALL, JOBS, STORY
from chip.ram import PIECE, Ram
from chip.writer import StoryWriter

from .pocket import OUTSIDE, translate
from .soc_t2 import FULL, T2Board
from .verilog import HERE, PROJECT

LAST_MARK = 2                               # words 0, 1 and 2 are marks, not text
OWN_WORDS = 2048


class StoryT2(T2Board):
    """model: a LanguageModel. pieces: the letters of each word, as bytes. examples: see StoryWriter.
    heat: above 1 for more surprising stories, below 1 for more usual ones. groups: see StoryWriter."""

    def __init__(self, model, pieces, examples, name="story", heat=0.8, all_words=False,
                 groups=None, **more):
        settings = {**FULL, "own_words": OWN_WORDS, "graphics_words": 1024, "commands": 1024, **more}
        self.ram_used = Ram(settings["ram_mb"], settings.get("mhz", 40))
        writer = self.writer = StoryWriter(model, examples, all_words, groups)
        if groups:                          # a group is out if its best word is e^7 times less likely than another
            writer.margin = max(round(7 * heat / (writer.word_step * groups["worth"])), 1)
        writer.load(self.ram_used, 0, settings["weight_bytes"], settings["memory_bytes"],
                    settings.get("teams", 1))
        self.pieces, self.teams = pieces, settings.get("teams", 1)
        if writer.dim % 8 or max(map(len, pieces)) > 62:
            raise ValueError("this model has words that are too long, or not a multiple of 8 numbers for each")

        at, tables = writer.ram_end, {}
        ends = np.cumsum([0] + [len(p) for p in pieces])
        for key, numbers in (("NUMBERS", writer.numbers), ("ANGLES", writer.angles), ("KNOWN", writer.known.astype(np.int32)),
                             ("PIECES", ends.astype(np.int32)), ("HALVES", FALL.astype(np.int32)),
                             ("LETTERS", np.frombuffer(b"".join(pieces) + bytes(-int(ends[-1]) % 4), np.uint8))):
            self.ram_used.write(at, numbers)
            tables[key] = at // 4
            at += -(-numbers.nbytes // PIECE) * PIECE
        tables["OPENINGS"] = at // 4         # 256 words for each story
        self.ram_bytes = at + 4096

        # A score that is one step lower makes a word 2^(-fall/64) as likely.
        fall = writer.word_step * np.log2(np.e) * 64 / heat
        self.closer = max(int(np.ceil(-np.log2(fall))), 0)      # so that one step of 1/64 is not lost
        self.fall = round(fall * 2 ** (self.closer + 10))
        if not 0 < self.fall < 2**15 or self.closer > 30:
            raise ValueError("the scores of this model are too small or too big")
        head_words = writer.head // 2
        names = tables | {
            "STORY_AT": writer.empty[0][0] // 4, "HEADS": len(writer.empty) // 2, "KEY_ROWS": writer.empty[0][1] // 4,
            "VALUE_ROWS": writer.empty[1][1] // 4, "VALUE_GROUPS": writer.empty[1][2], "WORD_SIZE": writer.dim // 2,
            "X": writer.places["X"] // 4, "TEAM_SIZE": writer.machine.size // 4, "TURNS": head_words, "TURN_AT": writer.places["ANGLES"] // 4,
            "BEST": writer.places["BEST"] // 4, "SET_POSITION": 0x15000000, "FALL": self.fall, "CLOSER": self.closer,
            "LAST_MARK": LAST_MARK, "GROUPS": 0, **dict.fromkeys(
                ("ALWAYS", "MARGIN", "MOST_GROUPS", "TOTALS", "GROUPS_AT", "BEST_AT", "SET_RUN", "JUMP", "SET_GROUP", "GROUP_PIECES", "FIND_BEST"), 0)}
        if groups:
            names |= {"GROUPS": len(groups["guide"]), "ALWAYS": groups["always"], "MARGIN": writer.margin,
                      "MOST_GROUPS": writer.most_groups, "TOTALS": writer.places["TOTALS"] // 4, "GROUPS_AT": writer.groups_at,
                      "BEST_AT": writer.best_at, "SET_RUN": encode("SET", 6, 0), "JUMP": encode("LOOP", 6, 0),
                      "SET_GROUP": encode("SET", 0, writer.first_group), "GROUP_PIECES": writer.group_pieces,
                      "FIND_BEST": encode("VEC", JOBS["BEST"], 64, 2, together=16) - 16}
        firmware, self.translation = translate((HERE / "storyteller.py").read_text(), names, room=settings["own_words"])
        super().__init__(name, firmware, [0], writer, ram=self.ram_used, **settings)

    def _request(self, openings, most, seeds):
        most = min(most, self.writer.max_words - 1)
        if not 0 < len(openings) <= self.teams or len(seeds) != len(openings):
            raise ValueError(f"this chip can write 1 to {self.teams} stories at the same time")
        result = [len(openings), most]
        for opening, seed in zip(openings, seeds):
            if not 0 < len(opening) <= most or not 0 < seed < 2**32:
                raise ValueError("this opening or seed is not possible")
            result += [*seed.to_bytes(4, "little"), len(opening), *(b for w in opening for b in int(w).to_bytes(2, "little"))]
        return result

    def tell(self, opening, most=100, seed=1, listen=None):
        """One story. Like tell_many, but without lists."""
        (text,), times = self.tell_many([opening], most, [seed], listen and (lambda story, byte: listen(byte)))
        return text, times

    def tell_many(self, openings, most=100, seeds=(1, 2, 3, 4), listen=None):
        """openings: numbers of the words of each story, the first is a mark. seeds: one for each. Returns
        ([the new text of each story, as bytes], the time of each letter and of each end in ticks).
        listen: is called with (which story, a byte), at once."""
        with tempfile.TemporaryDirectory(dir=self.folder) as folder:
            sent = Path(folder) / "bytes.hex"
            sent.write_text("\n".join(f"{b:02x}" for b in self._request(openings, most, seeds)))
            command = dict(args=[*self.turbo(), "tell", sent.relative_to(PROJECT).as_posix(), str(len(openings))], text=True,
                           cwd=PROJECT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            texts, times, ended = [[] for _ in openings], [], set()
            with subprocess.Popen(**command) as process:
                for line in process.stdout:
                    said = re.match(r"(SAID|END) (\d+) (?:(\d+) )?ticks=(\d+)", line)
                    if not said:
                        raise RuntimeError(line + process.stdout.read()[-1000:])
                    story = int(said[2])
                    times.append(int(said[4]))
                    if said[1] == "END":
                        ended.add(story)
                    else:
                        texts[story].append(int(said[3]))
                        if listen:
                            listen(story, int(said[3]))
        if len(ended) != len(openings):
            raise RuntimeError("the chip stopped too early")
        return [bytes(t) for t in texts], times

    def pick(self, scores, names, luck):
        """The same as pick() in storyteller.py. Returns (word, new luck)."""
        falls = np.minimum(int(scores[0]) - scores.astype(np.int64) >> self.closer, 0xFFFF) * self.fall >> 10
        chances = np.cumsum([int(FALL[f & 63]) >> (f >> 6) if f < 1024 else 0 for f in falls.tolist()]).tolist()
        for shift in (13, -17, 5):
            luck ^= (luck << shift if shift > 0 else luck >> -shift) & 0xFFFFFFFF
        last = next(i for i, c in enumerate(chances) if c * 10 >= chances[-1] * 9)
        goal = (luck >> 9 & 0x3FFF) * chances[last] >> 14
        return int(self.writer.known[names[next(i for i, c in enumerate(chances) if c > goal)]]), luck

    def tell_in_python(self, opening, most=100, seed=1, engine=False):
        """What the chip should write. engine: run the simulated engine too, tick by tick. Returns
        (text, words of the story, reports)."""
        (text,), (words,), reports = self.tell_many_in_python([opening], most, [seed], engine)
        return text, words, reports

    def tell_many_in_python(self, openings, most=100, seeds=(1, 2, 3, 4), engine=False):
        """The same for tell_many. Returns ([texts], [words], reports)."""
        self._request(openings, most, seeds)
        stories, texts, luck, reports = [[int(w) for w in o] for o in openings], [b""] * len(openings), list(seeds), []
        writing, readers = [True] * len(openings), [self.writer.story() for _ in openings if not engine]
        for position in range(min(most, self.writer.max_words - 1)):
            picking = [w and position + 1 >= len(s) for w, s in zip(writing, stories)]
            if engine:                      # a team whose story is over reads anything
                best, points, report = self.writer.step([s[min(position, len(s) - 1)] for s in stories], position, picking)
                reports.append(report)
            else:
                all_scores = {i: readers[i](words[position]) for i, words in enumerate(stories) if writing[i]}
                found = dict(zip(all_scores, [(None, None)] * len(stories)))
                if any(picking):
                    some = [i for i, p in enumerate(picking) if p]
                    found |= zip(some, self.writer.best([all_scores[i] for i in some], [getattr(readers[i], "guide", None) for i in some],
                                                        getattr(self.writer, "most_groups", 0)))
            for i, words in enumerate(stories):
                if not writing[i]:
                    continue
                if engine:
                    names, scores = best[i], points[i]
                else:
                    names, scores = found[i]
                if picking[i]:
                    word, luck[i] = self.pick(scores, names, luck[i])
                    if word <= LAST_MARK:
                        writing[i] = False
                    else:
                        words.append(word)
                        texts[i] += self.pieces[word]
            if not any(writing):
                break
        return texts, stories, reports
