"""The store room: counts bytes moved and the ticks needed to move them.

There can be two kinds of memory: small and fast on the chip, and big and slow
outside it.
"""


class Memory:
    def __init__(self, bytes_per_tick=16, outside_bytes_per_tick=16):
        if bytes_per_tick <= 0 or outside_bytes_per_tick <= 0:
            raise ValueError("memory speed must be more than 0")
        self.bytes_per_tick = bytes_per_tick
        self.outside_bytes_per_tick = outside_bytes_per_tick
        self.bytes_loaded = 0
        self.bytes_saved = 0
        self.outside_bytes = 0  # how many of those bytes used outside memory
        self.ticks = 0

    def _move(self, count, outside):
        speed = self.outside_bytes_per_tick if outside else self.bytes_per_tick
        if outside:
            self.outside_bytes += count
        # Round up: a partly filled tick still takes a whole tick.
        self.ticks += -(-count // speed)

    def load(self, count, outside=False):
        self.bytes_loaded += count
        self._move(count, outside)

    def save(self, count, outside=False):
        self.bytes_saved += count
        self._move(count, outside)
