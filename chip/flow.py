"""Smart fetching: only the weights that count come from the big RAM.

Most inputs of a layer are often 0, and then their weights do not matter. For a FLOW all weights
of one input lie together in the RAM (for 64 answers), and the inputs are read first. So only
the weights of inputs that are not 0 are asked for. When they arrive, all 64 multipliers
multiply them by that one input, and 64 totals grow at the same time.

In the RAM each block of 64 answers has 4 rows of 64 bytes with its biases, and then for each
input 64 bytes of weights, or 32 if a weight has 4 bits. hardware/flow.v does the same on every
tick, and explains the parts.
"""
import numpy as np

BLOCK, ROW = 64, 64            # answers at the same time; bytes in a row of the RAM
RING = 256                     # rows that may be on their way or waiting, if the weights memory has so many


def flow_bytes(weights, biases, half):
    """How a layer lies in the RAM. half: weights are numbers of 4 bits, for a list of 16."""
    result = []
    for first in range(0, len(biases), BLOCK):
        some = weights[:, first:first + BLOCK]
        result += [biases[first:first + BLOCK].astype("<i4").tobytes(),
                   (some[:, ::2] | some[:, 1::2] << 4).astype(np.uint8).tobytes() if half else some.astype(np.int8).tobytes()]
    return b"".join(result)


class Flow:
    """One FLOW, tick by tick. The names are those of flow.v."""

    def __init__(self, first, inputs_at, answers_at, words, blocks, size, half, shift, table, room, teams=1):
        self.teams = teams                  # each has its own inputs and answers, for the same weights
        self.first, self.inputs_at, self.to, self.words = first, inputs_at, answers_at, words
        self.size, self.half, self.shift, self.table = size, half, shift, table
        self.rows = -(-words // 4)
        self.active, self.room = True, min(RING, room)
        self.blocks_left, self.base, self.biases_left, self.rows_left, self.row = blocks, first, 4, self.rows, 0
        self.read_1 = self.kept = False
        self.numbers = self.now = np.zeros((teams, 16), np.int64)
        self.left, self.now_row, self.next_row = [], 0, 0       # left: which of "now" still need weights
        self.asked = self.popped = 0
        self.notes, self.ring = [], []      # (biases, odd, input), and the rows that came
        self.moves_left = self.first_moves = 4
        self.gap = 0
        self.moves = [False, False]
        self.totals = np.zeros((teams, 4, 16), dtype=np.int64)
        self.loaded = self.saved = self.outside = self.multiplications = self.decoded = 0

    def tick(self, read, wires):
        """read(place, size): the inputs, a row for each team. Returns (place, 16 answers for each) to save, or None."""
        # What to do now, from what is known at the start of the tick.
        biases = self.biases_left > 0
        ask, last = self.asked - self.popped < self.room and (biases or len(self.left) > 0), len(self.left) == 1
        question = None
        if ask and biases:
            question, note = (self.base + 4 - self.biases_left, None), (True, 0, 0)
        elif ask:
            index = 16 * self.now_row + self.left[0]
            question = (self.base + 4 + (index >> self.half), index & 1 if self.half else None)
            note = False, index & 1 if self.half else 0, self.now[:, self.left[0]]
        taken, arrived = wires.tick(question)
        valid = self.read_1 or self.kept
        empty = not self.left or (not biases and taken and last)
        use_next = valid and empty
        reading = self.rows_left > 0 and (not valid or use_next)
        block_ends = self.blocks_left > 0 and not biases and self.rows_left == 0 and not valid and empty
        pop_empty = self.blocks_left == 0 and self.asked == self.popped
        pop_biases = pop_empty or self.notes[0][0] if self.notes or pop_empty else False
        pop = (self.moves_left > 0 if pop_empty else len(self.ring) > 0) and not (pop_biases and self.gap)
        if self.moves_left == 0 and not any(self.moves):
            self.active = False
        answer = None

        # The worker.
        self.gap = max(self.gap - 1, 0)
        self.moves = [pop and pop_biases, self.moves[0]]
        if pop:
            if pop_empty:
                self.moves_left -= 1
            else:
                _, odd, number = self.notes.pop(0)
                row = self.ring.pop(0)
                self.popped += 1
                self.loaded += ROW // 2 if self.half and not pop_biases else ROW
            if pop_biases:
                if self.first_moves:
                    self.first_moves -= 1
                else:
                    out = self.totals[:, 0]
                    if self.size == 1:      # round, shrink, and turn negatives into 0
                        out = np.clip(out + ((1 << self.shift) >> 1) >> self.shift, 0, 127).astype(np.int8)
                    elif out.min() < -2**31 or out.max() >= 2**31:
                        raise OverflowError("a total went past 32 bits")
                    else:
                        self.gap = 3
                        out = out.astype(np.int32)
                    answer = self.to, out
                    self.to += out[0].nbytes
                new = np.zeros(16, np.int64) if pop_empty else row.view("<i4").astype(np.int64)
                self.totals = np.concatenate([self.totals[:, 1:], np.broadcast_to(new, (self.teams, 1, 16))], axis=1)
            else:
                if self.half:
                    small = row[ROW // 2 * odd:][:ROW // 2]
                    weights = self.table[np.stack([small & 15, small >> 4], axis=1).reshape(-1)]
                    self.decoded += BLOCK
                else:
                    weights = row.view(np.int8).astype(np.int64)
                self.totals = self.totals + number[:, None, None] * weights.reshape(4, 16)
                self.multiplications += BLOCK * self.teams

        # The ring.
        if arrived is not None:
            self.ring.append(arrived)
            size = ROW // 2 if self.half and not self.notes[len(self.ring) - 1][0] else ROW
            self.saved += size
            self.outside += size

        # The asker.
        if taken:
            self.asked += 1
            self.notes.append(note)
            if biases:
                self.biases_left -= 1
            else:
                self.left = self.left[1:]
        if use_next:
            self.now, self.now_row = self.numbers, self.next_row
            count = min(4 * (self.words - 4 * self.next_row), 16)
            self.left = [i for i in range(count) if self.now[:, i].any()]
            self.next_row += 1
        self.kept = valid and not use_next
        self.read_1 = reading
        if reading:
            self.numbers = read(self.inputs_at + 16 * self.row, 16).astype(np.int64)
            self.loaded += 16 * self.teams
            self.row += 1
            self.rows_left -= 1
        if block_ends:
            self.blocks_left -= 1
            self.base += 4 + (4 * self.words >> self.half)
            self.biases_left = 4 if self.blocks_left else 0
            self.rows_left = self.rows if self.blocks_left else 0
            self.row = self.next_row = 0
        return answer
