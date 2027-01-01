"""A very small assembler: turns RISC-V text into the numbers a processor reads.

It knows most of the basic instructions (RV32I), and MUL, which only the fast processor of
Sillu Neo has.
"""
import re

NAMES = ("zero ra sp gp tp t0 t1 t2 s0 s1 a0 a1 a2 a3 a4 a5 a6 a7 "
         "s2 s3 s4 s5 s6 s7 s8 s9 s10 s11 t3 t4 t5 t6").split()
BRANCHES = {"beq": 0, "bne": 1, "blt": 4, "bge": 5, "bltu": 6, "bgeu": 7}
WITH_NUMBER = {"addi": 0, "slti": 2, "sltiu": 3, "xori": 4, "ori": 6, "andi": 7}
SHIFTS = {"slli": (1, 0), "srli": (5, 0), "srai": (5, 0x400)}
WITH_REGISTERS = {"add": 0, "sll": 1, "slt": 2, "sltu": 3, "xor": 4, "srl": 5, "or": 6,
                  "and": 7, "sub": 0x20 << 5, "sra": 0x20 << 5 | 5, "mul": 1 << 5}
LOADS = {"lb": 0, "lh": 1, "lw": 2, "lbu": 4, "lhu": 5}
STORES = {"sb": 0, "sh": 1, "sw": 2}


def _check(value, bits):
    if not -(1 << bits - 1) <= value < 1 << bits - 1:
        raise ValueError(f"{value} is too big")
    return value


def _with_number(operation, function, to, base, value):
    return (_check(value, 12) & 0xFFF) << 20 | base << 15 | function << 12 | to << 7 | operation


def assemble_riscv(text, constants=None):
    """Returns a list of 32-bit numbers."""
    labels, lines, address = dict(constants or {}), [], 0
    for number, line in enumerate(text.splitlines(), 1):
        line = line.split("#")[0].strip()
        if line.endswith(":"):
            if line[:-1] in labels:
                raise ValueError(f"line {number}: {line[:-1]} is used twice")
            labels[line[:-1]] = address
        elif line:
            name, _, rest = line.partition(" ")
            parts = [p for p in re.split(r"[,\s()]+", rest) if p]
            lines.append((number, address, name, parts))
            address += 8 if name == "li" else 4

    def value(part):
        return labels[part] if part in labels else int(part, 0)

    words = []
    for number, here, name, p in lines:
        try:
            if name == "li":  # always two instructions, so labels stay simple
                to, full = NAMES.index(p[0]), value(p[1]) & 0xFFFFFFFF
                low = (full & 0xFFF ^ 0x800) - 0x800
                words += [(full - low & 0xFFFFF000) | to << 7 | 0x37,
                          _with_number(0x13, 0, to, to, low)]
            elif name in WITH_NUMBER:
                words.append(_with_number(0x13, WITH_NUMBER[name], NAMES.index(p[0]),
                                          NAMES.index(p[1]), value(p[2])))
            elif name in SHIFTS:
                function, extra = SHIFTS[name]
                if not 0 <= value(p[2]) < 32:
                    raise ValueError("shifts are from 0 to 31")
                words.append(_with_number(0x13, function, NAMES.index(p[0]),
                                          NAMES.index(p[1]), value(p[2]) | extra))
            elif name in WITH_REGISTERS:
                to, one, two = map(NAMES.index, p)
                f7, f3 = divmod(WITH_REGISTERS[name], 32)
                words.append(f7 << 25 | two << 20 | one << 15 | f3 << 12 | to << 7 | 0x33)
            elif name in LOADS or name == "jalr":
                words.append(_with_number(*((0x03, LOADS[name]) if name in LOADS else (0x67, 0)),
                                          NAMES.index(p[0]), NAMES.index(p[2]), value(p[1])))
            elif name in STORES:
                v = _check(value(p[1]), 12) & 0xFFF
                words.append(v >> 5 << 25 | NAMES.index(p[0]) << 20 | NAMES.index(p[2]) << 15
                             | STORES[name] << 12 | (v & 31) << 7 | 0x23)
            elif name in BRANCHES:
                v = _check(value(p[2]) - here, 13)
                words.append((v >> 12 & 1) << 31 | (v >> 5 & 63) << 25 | NAMES.index(p[1]) << 20
                             | NAMES.index(p[0]) << 15 | BRANCHES[name] << 12
                             | (v >> 1 & 15) << 8 | (v >> 11 & 1) << 7 | 0x63)
            elif name in ("j", "jal"):
                to = 0 if name == "j" else NAMES.index(p[0])
                v = _check(value(p[-1]) - here, 21)
                words.append((v >> 20 & 1) << 31 | (v >> 1 & 1023) << 21 | (v >> 11 & 1) << 20
                             | (v >> 12 & 255) << 12 | to << 7 | 0x6F)
            else:
                raise ValueError(f"unknown instruction {name}")
        except (ValueError, IndexError) as error:
            raise ValueError(f"line {number}: {error}") from None
    return words
