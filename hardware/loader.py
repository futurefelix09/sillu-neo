"""The loader: a small program that stays at the end of the processor's memory. It copies
another program from a flash chip into all the memories of Sillu Neo, and starts it.

After a reset the processor jumps to it, so a reset always loads the program again. It says
"?" on the serial port and waits for a byte. The lowest four bits choose a program. If there is
none with this number, it asks again. If the program is damaged, it says "!" and asks again.

The flash chip begins with 16 numbers: where each program is (-1 = none). A program is a row of
pieces: address, how many words, words. The last piece has no words, and instead of an address it
has a number that makes the sum of everything 0.
"""
import numpy as np

from .riscv import assemble_riscv

COMMANDS, WEIGHTS, DOTS, COLOURS, GRAPHICS = 0xB0000000, 0xC0000000, 0xD0000000, 0xE0000000, 0x50000000
RAM, RAM_PART = 0x10000000, 0xF0000000
LOADER_WORDS = 64
PROGRAMS = 16

LOADER = """
        li s0, 0x90000000       # the flash chip
        li s1, 0x40000000       # the serial port
        li s2, 13               # dots come eight in a word
    ask:
        li a0, 63               # "?"
        sw a0, 0(s1)
        lw a1, 0(s1)
        andi a1, a1, 15
        slli a1, a1, 2
        sw a1, 0(s0)            # look in the table
        lw a2, 0(s0)
        blt a2, zero, ask
        sw a2, 0(s0)            # go to the program
        li a5, 0                # the sum of everything
    piece:
        lw a3, 0(s0)
        lw a4, 0(s0)
        add a5, a5, a3
        add a5, a5, a4
        beq a4, zero, finished
        srli t0, a3, 28
    copy:
        lw a0, 0(s0)
        add a5, a5, a0
        beq t0, s2, dots
        sw a0, 0(a3)
        addi a3, a3, 4
    next:
        addi a4, a4, -1
        bne a4, zero, copy
        j piece
    dots:
        li t1, 8
    one:
        sw a0, 0(a3)
        addi a3, a3, 4
        srli a0, a0, 4
        addi t1, t1, -1
        bne t1, zero, one
        j next
    finished:
        beq a5, zero, good
        li a0, 33               # "!"
        sw a0, 0(s1)
        j ask
    good:
        jalr zero, 4(zero)      # the program begins at word 1
"""


def loader_memory(room):
    """The processor's memory with only the loader. room: its size in words."""
    code = assemble_riscv(LOADER)
    if len(code) > LOADER_WORDS:
        raise ValueError(f"the loader has {len(code)} words")
    at = room - LOADER_WORDS
    return assemble_riscv("j THE_LOADER", {"THE_LOADER": 4 * at}) + [0] * (at - 1) + code


def program_pieces(pieces):
    """The bytes for one program. pieces: list of (address, words)."""
    words = []
    for address, numbers in pieces:
        numbers = [int(n) & 0xFFFFFFFF for n in numbers]
        if numbers:
            words += [address, len(numbers), *numbers]
    words += [-sum(words) & 0xFFFFFFFF, 0]
    return np.array(words, dtype="<u4").tobytes()


def flash_contents(programs):
    """programs: {number from 0 to 15: list of pieces}. Returns the bytes for the flash chip."""
    table, contents = [0xFFFFFFFF] * PROGRAMS, b""
    for number, pieces in programs.items():
        table[number] = 4 * PROGRAMS + len(contents)
        contents += program_pieces(pieces)
    return np.array(table, dtype="<u4").tobytes() + contents


def ram_pieces(place, numbers):
    """The pieces for bytes that belong in the big RAM."""
    words, pieces = np.pad(numbers, (0, -len(numbers) % 4)).view("<u4"), []
    while len(words):                       # the processor sees 256 MB of it at a time
        part, at = divmod(place, 1 << 28)
        count = min(len(words), (1 << 28) - at >> 2)
        pieces += [(RAM_PART, [part]), (RAM + at, words[:count].tolist())]
        place, words = place + 4 * count, words[count:]
    return pieces


def picture_pieces(pictures):
    """The pieces for a Pictures set."""
    dots = np.asarray(pictures.dots).reshape(-1, 8).astype(np.int64)
    colours = np.asarray(pictures.colours).reshape(-1, 3).astype(np.int64)
    return [(DOTS, (dots << 4 * np.arange(8)).sum(axis=1).tolist()),
            (COLOURS, (colours << np.array([16, 8, 0])).sum(axis=1).tolist())]
