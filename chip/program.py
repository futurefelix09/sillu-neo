"""Turns a program written in words into the 32-bit numbers the chip reads.

Each command is one 32-bit number:

    4 bits: which command | 4 bits: which register | 24 bits: a signed value
"""

from functools import lru_cache

from .vector import JOBS

# How each command is written: "r" = register, "v" = value, "l" = label,
# "j" = a job for the vector unit (stored where the register normally goes).
COMMANDS = {
    "STOP": (0, ""),     # finish
    "SET": (1, "rv"),    # register = value
    "ADD": (2, "rv"),    # register = register + value
    "LOADA": (3, "rv"),  # fetch a block for A; register = address, value = row step
    "LOADB": (4, "rv"),  # fetch a block for B
    "MUL": (5, ""),      # multiply the blocks and add to the totals
    "SAVE": (6, "rv"),   # write the totals to memory, then clear them
    "LOOP": (7, "rl"),   # register = register - 1; if above 0, jump to label
    "SAVE8": (8, "rv"),  # like SAVE, but shrink each total to 0..127 (1 byte)
    "SHIFT": (9, "v"),   # how much SAVE8 shrinks: divide by 2 this many times
    "BIAS": (10, "r"),   # start every row of totals from numbers in memory
    "STREAM": (11, "v"),  # like many LOADA, LOADB and MUL in a row, without stopping
    "VEC": (12, "jv"),   # vector unit: job, numbers per row
    "STREAM4": (13, "v"),  # like STREAM, but B is stored with 4 bits per weight
    "SWAP": (14, "r"),   # exchange a register with r0
    "ONE": (15, "rv"),   # one row of A times B, fetching B only where A is not 0
}
NAMES = {code: name for name, (code, _) in COMMANDS.items()}
REGISTERS = 8


def encode(name, register=0, value=0):
    if not 0 <= register < (len(JOBS) if name == "VEC" else REGISTERS):
        raise ValueError(f"registers are r0 to r{REGISTERS - 1}")
    if not -(2**23) <= value < 2**23:
        raise ValueError(f"value {value} does not fit in 24 bits")
    return COMMANDS[name][0] << 28 | register << 24 | value & 0xFFFFFF


@lru_cache(maxsize=None)
def decode(word):
    """Return (name, register, value)."""
    code, register, value = word >> 28, word >> 24 & 0xF, word & 0xFFFFFF
    limit = len(JOBS) if NAMES.get(code) == "VEC" else REGISTERS
    if code not in NAMES or register >= limit:
        raise ValueError(f"unknown command {word:#010x}")
    if value >= 2**23:  # the top bit means the value is negative
        value -= 2**24
    return NAMES[code], register, value


def assemble(text):
    """Translate program text into a list of 32-bit numbers."""
    labels, lines = {}, []
    for number, line in enumerate(text.splitlines(), 1):
        line = line.split("#")[0].strip()
        if line.endswith(":"):
            label = line[:-1].strip()
            if label in labels:
                raise ValueError(f"line {number}: label {label} is used twice")
            labels[label] = len(lines)
        elif line:
            lines.append((number, line))

    words = []
    for number, line in lines:
        try:
            name, *rest = line.split(maxsplit=1)
            name = name.upper()
            if name not in COMMANDS:
                raise ValueError(f"unknown command {name}")
            kinds = COMMANDS[name][1]
            parts = [p.strip() for p in rest[0].split(",")] if rest else []
            if len(parts) != len(kinds):
                raise ValueError(f"{name} needs {len(kinds)} operands")
            register = value = 0
            for kind, part in zip(kinds, parts):
                if kind == "r":
                    if part[:1].lower() != "r" or not part[1:].isdecimal():
                        raise ValueError(f"{part} is not a register")
                    register = int(part[1:])
                elif kind == "j":
                    if part.upper() not in JOBS:
                        raise ValueError(f"the vector unit has no job {part}")
                    register = JOBS.index(part.upper())
                elif kind == "v":
                    value = int(part)
                elif part in labels:
                    value = labels[part]
                else:
                    raise ValueError(f"no label called {part}")
            words.append(encode(name, register, value))
        except ValueError as error:
            raise ValueError(f"line {number}: {error}") from None
    return words
