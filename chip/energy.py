"""Estimates the energy a run would use on a real chip.

Energy costs are the published 45 nm figures from M. Horowitz, "Computing's
energy problem", ISSCC 2014. Newer factories use less, but the main lesson
stays: moving data from outside the chip costs far more than calculating.

Not counted: leakage, the clock, and passing numbers between calculators.
A real chip would therefore use more. Use this to compare designs.
"""
MULTIPLY_PJ = 0.2          # one 8-bit multiply
ADD_PJ = 0.1               # one 32-bit add
VECTOR_PJ = 3.7 + 0.9      # one 32-bit decimal multiply and add
OUTSIDE_PJ = 1300 / 8      # one byte from memory outside the chip (lowest figure)
COMMAND_PJ = 10 / 2        # one 4-byte command from a small 8 KB memory


def on_chip_pj(memory_bytes):
    """One byte from on-chip memory. Bigger memories cost more per byte.

    Fits the paper's 8 KB, 32 KB and 1 MB figures (10, 20, 100 pJ per 8 bytes).
    """
    return 10 * max(memory_bytes / 8192, 1) ** 0.5 / 8


def energy_nj(report, memory_bytes, input_bytes, on_chip=True, skip_zeros=True):
    """Return energy in nanojoules, split by what used it.

    memory_bytes: size of the on-chip memory.
    input_bytes: new data (the images) that must arrive from outside the chip.
    """
    work = report.multiplications
    if skip_zeros:
        work -= report.zero_multiplications
    moved = report.bytes_loaded + report.bytes_saved - report.outside_bytes
    if on_chip:
        per_byte = on_chip_pj(memory_bytes)
        arriving = input_bytes * (OUTSIDE_PJ + per_byte)
    else:
        per_byte, arriving = OUTSIDE_PJ, 0  # already counted in the bytes moved
    parts = {
        "calculating": (work * (MULTIPLY_PJ + ADD_PJ)
                        + report.decoded_weights * MULTIPLY_PJ),
        "moving data": moved * per_byte,
        "images arriving": arriving,
        "commands": report.command_ticks * COMMAND_PJ,
    }
    if report.outside_bytes:
        parts["outside memory"] = report.outside_bytes * OUTSIDE_PJ
    if report.vector_ops:
        parts["vector unit"] = report.vector_ops * VECTOR_PJ
    return {name: pj / 1000 for name, pj in parts.items()}
