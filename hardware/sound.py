"""The sound part of Sillu Neo (sound.v) in normal Python, with exactly the same numbers.

    voices = Voices()
    voices.play(0, note(440, fade=5))
    save("a.wav", [voices.next() for _ in range(20000)])
"""
import wave

import numpy as np

CLOCK = 40_000_000
RATE = CLOCK / 1024             # new loudness for the loudspeaker, this often each second
SQUARE, TRIANGLE, SAW, NOISE = range(4)


def note(pitch, loud=40, fade=4, shape=SQUARE, slide=0):
    """The number to write for a note. pitch: vibrations per second. The rest is in sound.v."""
    step = round(pitch * 65536 / RATE)
    if not (0 <= step < 1 << 15 and 0 <= loud < 64 and 0 <= fade < 16 and 0 <= shape < 4 and -16 <= slide < 16):
        raise ValueError("this note does not fit")
    word = loud << 26 | fade << 22 | shape << 20 | (slide & 31) << 15 | step
    return word - (1 << 32) if word >> 31 else word     # as the processor sees it


class Voices:
    def __init__(self):
        self.voices, self.waiting = [None] * 4, {}
        self.random, self.slow = 0xACE1, 0

    def play(self, voice, word):
        self.waiting[voice] = word & 0xFFFFFFFF

    def next(self):
        """The loudness from 8 to 1016 for the next 1024 ticks. 512 is silence."""
        total = 0
        for i in range(4):
            if i in self.waiting:
                w = self.waiting.pop(i)
                self.voices[i] = {"loud": w >> 26, "fade": w >> 22 & 15, "shape": w >> 20 & 3,
                                  "slide": ((w >> 15 & 31) ^ 16) - 16, "pitch": w & 0x7FFF,
                                  "phase": 0, "faded": 0, "noise": 0} if w >> 26 else None
            v = self.voices[i]
            if v is None:
                continue
            v["phase"] += v["pitch"]
            if v["phase"] >> 16:
                v["phase"] &= 0xFFFF
                r = self.random
                v["noise"] = r & 1
                self.random = ((r ^ r >> 2 ^ r >> 3 ^ r >> 5) & 1) << 15 | r >> 1
            if self.slow == 0:
                v["pitch"] += v["slide"]
                fades = v["fade"] != 0 and (v["faded"] + 1 & 15) == v["fade"]
                v["faded"] = 0 if fades else v["faded"] + 1 & 15
                v["loud"] -= fades
                if not 0 <= v["pitch"] < 1 << 15 or fades and v["loud"] == 0:
                    self.voices[i] = None
                    continue
            p = v["phase"]
            high = (63 * (p >> 15), (p >> 9 & 63) ^ 63 * (p >> 15), p >> 10, 63 * v["noise"])[v["shape"]]
            total += (high - 32) * v["loud"]
        self.slow = self.slow + 1 & 63
        return 512 + (total >> 4)


def save(path, loudness):
    """Save it as a sound file that every computer can play."""
    with wave.open(str(path), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(round(RATE))
        file.writeframes(((np.array(loudness) - 512) * 60).astype("<i2").tobytes())
