"""The big RAM of Sillu Neo, in its own chip next to ours: up to 2 GB.

It behaves like an LPDDR4 chip, the RAM of many phones. That matters for speed:

    speed     such a chip has two lanes ("channels"), and 6.4 GB can move on each in a second.
              Rows take turns: even ones are on the first lane, and odd ones on the other
    waiting   an answer comes 100 ns after the question. But new questions can be asked
              while the old ones are still on their way
    resting   every 3.9 us it takes no questions for 280 ns, to refresh what it stores

These are typical numbers. The wires of a real LPDDR4 chip need more circuits (a "PHY"), which
are not part of this project. hardware/test_ram.v and turbo_t2.cs do exactly the same.
"""
import numpy as np

SPEED, WAIT, EVERY, REST = 6400, 100, 3900, 280      # million bytes a second on each lane, then nanoseconds
MOST = 2048                                          # megabytes
PIECE = 128                                          # FETCH copies pieces of so many bytes
CHUNK = 1 << 20


def times(mhz=40):
    """The same for a clock: its MHz, ticks to wait, ticks between rests, ticks of rest."""
    def ticks(ns):
        return max(1, -(-ns * mhz // 1000))
    return mhz, ticks(WAIT), EVERY * mhz // 1000, ticks(REST)


class Ram:
    """megabytes: how big. row: how many bytes the chip's wires carry in one tick."""

    def __init__(self, megabytes, mhz=40):
        if not 0 < megabytes <= MOST or megabytes & megabytes - 1:
            raise ValueError(f"the RAM can have 1, 2, 4... {MOST} MB")
        self.size, self.mhz, self.chunks = megabytes << 20, mhz, {}     # only used parts take room

    def _parts(self, place, size):
        if place < 0 or place + size > self.size:
            raise ValueError(f"address {place} is outside the RAM")
        done = 0
        while done < size:
            chunk, at = divmod(place + done, CHUNK)
            some = min(size - done, CHUNK - at)
            yield chunk, slice(at, at + some), slice(done, done + some)
            done += some

    def write(self, place, numbers):
        numbers = np.asarray(numbers).reshape(-1).view(np.uint8)
        for chunk, there, here in self._parts(place, len(numbers)):
            self.chunks.setdefault(chunk, np.zeros(CHUNK, np.uint8))[there] = numbers[here]

    def read(self, place, size):
        result = np.zeros(size, np.uint8)
        for chunk, there, here in self._parts(place, size):
            if chunk in self.chunks:
                result[here] = self.chunks[chunk][there]
        return result


class Wires:
    """Between the AI engine and the RAM, one tick at a time."""

    def __init__(self, ram, row):
        self.ram, self.row = ram, row
        mhz, self.wait, self.every, self.rest = times(ram.mhz)
        # Each tick allows SPEED / mhz bytes more. Counted in parts of a byte, to stay exact.
        self.cost = row * mhz
        self.most = 2 * self.cost + SPEED       # a lane can keep one question waiting
        self.may, self.now = [self.most] * 2, 0 # what each lane may still bring now; ticks so far
        self.asked = None                       # the question on the wires
        self.coming = []                        # [(tick, row of the RAM)]

    def tick(self, question):
        """question: which row to ask next, or None. (row, 0) or (row, 1) asks only for the first
        or second half of a row, which costs half. Returns (was it taken, what arrived or None)."""
        self.now += 1
        ready = self.now % self.every >= self.rest and min(self.may) >= self.cost
        arrived = None
        if self.coming and self.coming[0][0] == self.now:
            row, half = self.coming.pop(0)[1]
            arrived = self.ram.read(row * self.row, self.row)
            if half is not None:
                arrived[self.row // 2 * (1 - half):][:self.row // 2] = 0        # not sent
        free = self.asked is None or ready
        if self.asked is not None and ready:
            self.coming.append((self.now + self.wait, self.asked))
            self.may[self.asked[0] & 1] -= self.cost if self.asked[1] is None else self.cost // 2
        self.may = [min(may + SPEED, self.most) for may in self.may]
        if free:
            self.asked = question if question is None or isinstance(question, tuple) else (question, None)
        return free and question is not None, arrived
