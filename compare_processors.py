"""A fair race between our processor and PicoRV32: size, speed and switching.

    python compare_processors.py     (1 to 2 minutes)

All three PicoRV32 versions have their cycle counters turned off, because ours
has none. "fast" adds its quick shifter. "small" has a slower shifter and drops
its check for badly placed addresses, which ours keeps.
"""
import json
import re
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from hardware.riscv import assemble_riscv
from hardware.verilog import BUILD, HERE, PROJECT, run_tool

WORDS = 1024
EBREAK = 0x00100073
OURS, PICO, FAST, SMALL = "Ours", "PicoRV32", "Pico fast", "Pico small"
SETTINGS = {  # extra PicoRV32 settings
    PICO: {}, FAST: {"BARREL_SHIFTER": 1},
    SMALL: {"TWO_STAGE_SHIFT": 0, "CATCH_MISALIGN": 0},
}

# Data starts at byte 2048. Every job stops at EBREAK.
JOBS = {
    "Copy 100 words": """
    li s0, 2048
    li s1, 3072
    li t0, 100
again:
    lw t1, 0(s0)
    sw t1, 0(s1)
    addi s0, s0, 4
    addi s1, s1, 4
    addi t0, t0, -1
    bne t0, zero, again""",
    "Sort 24 numbers": """
    li s0, 2048
    li s1, 2144
    addi t0, s0, 4
outer:
    lw t1, 0(t0)
    addi t2, t0, 0
inner:
    beq t2, s0, place
    lw t3, -4(t2)
    bge t1, t3, place
    sw t3, 0(t2)
    addi t2, t2, -4
    j inner
place:
    sw t1, 0(t2)
    addi t0, t0, 4
    bne t0, s1, outer""",
    "Find the best of 100": """
    li s0, 2048
    li t0, 100
    lw a0, 0(s0)
    li a1, 0
    li t1, 0
again:
    lw t2, 0(s0)
    bge a0, t2, skip
    addi a0, t2, 0
    addi a1, t1, 0
skip:
    addi s0, s0, 4
    addi t1, t1, 1
    bne t1, t0, again
    li s1, 3072
    sw a0, 0(s1)
    sw a1, 4(s1)""",
    "Error check (CRC-32)": """
    li s0, 2048
    li s1, 2080
    li a0, 0xffffffff
    li a1, 0xedb88320
next:
    lbu t0, 0(s0)
    xor a0, a0, t0
    li t1, 8
bit:
    andi t2, a0, 1
    srli a0, a0, 1
    beq t2, zero, skip
    xor a0, a0, a1
skip:
    addi t1, t1, -1
    bne t1, zero, bit
    addi s0, s0, 1
    bne s0, s1, next
    li s1, 3072
    sw a0, 0(s1)""",
    "Multiply 30 pairs": """
    li s0, 2048
    li s1, 3072
    li t0, 30
next:
    lbu t1, 0(s0)
    lbu t2, 1(s0)
    li t3, 0
again:
    andi t4, t2, 1
    beq t4, zero, skip
    add t3, t3, t1
skip:
    slli t1, t1, 1
    srli t2, t2, 1
    bne t2, zero, again
    sw t3, 0(s1)
    addi s0, s0, 2
    addi s1, s1, 4
    addi t0, t0, -1
    bne t0, zero, next""",
    "Unpack bits": """
    li s0, 2048
    li s1, 3072
    li t0, 60
    li a1, 0
next:
    lw t1, 0(s0)
    srli t2, t1, 27
    srl t3, t1, t2
    sll t4, t1, t2
    or t5, t3, t4
    sb t5, 0(s1)
    srai t5, t1, 19
    sh t5, 2(s1)
    addi s0, s0, 4
    addi s1, s1, 4
    addi t0, t0, -1
    bne t0, zero, next""",
}


def files(name, folder):
    """The Verilog for one processor, with the same plain connections for all."""
    if name == OURS:
        return [HERE / "processor.v"]
    settings = {"ENABLE_COUNTERS": 0, "ENABLE_COUNTERS64": 0, **SETTINGS[name]}
    wrapper = folder / f"{name.replace(' ', '_')}.v"
    wrapper.write_text(f"""
module processor (input clk, input reset, output stuck, output valid, input ready,
    output [31:0] address, output [31:0] data_out, output [3:0] write_bytes, input [31:0] data_in);
    picorv32 #({', '.join(f'.{k}({v})' for k, v in settings.items())}) p (
        .clk(clk), .resetn(!reset), .trap(stuck), .mem_valid(valid), .mem_ready(ready),
        .mem_addr(address), .mem_wdata(data_out), .mem_wstrb(write_bytes), .mem_rdata(data_in),
        .pcpi_wr(1'b0), .pcpi_rd(32'd0), .pcpi_wait(1'b0), .pcpi_ready(1'b0), .irq(32'd0));
endmodule
""")
    return [wrapper, HERE / "others" / "picorv32.v"]


def memories():
    data = np.random.default_rng(5).integers(0, 2**32, WORDS, dtype=np.uint64)
    result = []
    for text in JOBS.values():
        code = assemble_riscv(text) + [EBREAK]
        memory = data.copy()
        memory[:512] = EBREAK
        memory[:len(code)] = code
        result.append(memory)
    return result


def run_jobs(sources, folder, tag, waves=False):
    """Returns (ticks for each job, memory after all jobs)."""
    program = folder / "jobs.hex"
    simulator, answer = folder / f"{tag}.vvp", folder / f"{tag}.hex"
    run_tool("iverilog", "-g2005", "-s", "test_processor", "-Ptest_processor.MAX_WAIT=1",
             f"-Ptest_processor.PROGRAMS={len(JOBS)}", "-o", simulator,
             HERE / "test_processor.v", *sources,
             *([] if any("picorv32.v" in str(s) for s in sources)
               else [HERE / "others" / "picorv32.v"]))
    short = [p.relative_to(PROJECT).as_posix() for p in (program, answer)]
    output = run_tool("vvp", "-n", simulator, f"+programs={short[0]}", f"+answer={short[1]}",
                      *([f"+waves={(folder / tag).relative_to(PROJECT).as_posix()}.vcd"]
                        if waves else []))
    found = re.findall(r"PROGRAM \d+ stuck=(.) ticks=(\d+)", output)
    assert len(found) == len(JOBS) and all(s == "1" for s, _ in found), f"{sources[0].name}, {tag}: {found}"
    return [int(t) for _, t in found], answer.read_text()


def count_flips(path):
    """How many times any wire changed, after reset. Each one costs energy."""
    names, flips, last, started = {}, 0, {}, False
    with open(path) as lines:
        for line in lines:
            first = line[0]
            if first in "01x":
                key = line[1:-1]
                if started and last.get(key) != line[0]:
                    flips += 1
                last[key] = line[0]
            elif first == "b":
                value, key = line[1:-1].split()
                value = value.zfill(names[key]) if value[0] != "x" else value.rjust(names[key], "x")
                if started and key in last:
                    flips += sum(a != b for a, b in zip(value, last[key]))
                last[key] = value
            elif line.startswith("$var"):
                parts = line.split()
                names[parts[3]] = int(parts[2])
            elif first == "#":
                started = int(line[1:]) > 40000
    return flips


def measure(name):
    folder = Path(tempfile.mkdtemp(dir=BUILD, prefix="race_"))
    try:
        (folder / "jobs.hex").write_text(
            "\n".join(f"{int(w):08x}" for memory in memories() for w in memory))
        sources = files(name, folder)
        read = "read_verilog " + " ".join(p.relative_to(PROJECT).as_posix() for p in sources)
        place = folder.relative_to(PROJECT).as_posix()
        ticks, answers = run_jobs(sources, folder, "real")

        # Size on a small FPGA, aiming for 50 MHz and saving space otherwise.
        run_tool("yosys", "-q", "-p", f"{read}; scratchpad -set abc9.D 20000; "
                 f"synth_ecp5 -top processor -json {place}/ecp5.json")
        run_tool("nextpnr-ecp5", "--25k", "--package", "CABGA381", "--json",
                 folder / "ecp5.json", "--lpf-allow-unconstrained", "--freq", "50",
                 "--timing-allow-fail", "--seed", "1", "--report", folder / "report.json")
        report = json.loads((folder / "report.json").read_text())

        # The same design as basic logic gates, as for a factory-made chip.
        run_tool("yosys", "-q", "-p", f"{read}; synth -flatten -top processor; "
                 "abc -g AND,NAND,OR,NOR,XOR,XNOR,MUX; opt_clean -purge; "
                 f"tee -q -o {place}/gates.json stat -json; "
                 f"write_verilog -noattr {place}/gates.v")
        cells = json.loads((folder / "gates.json").read_text())["design"]["num_cells_by_type"]
        storage = sum(v for k, v in cells.items() if "DFF" in k)
        gate_ticks, gate_answers = run_jobs([folder / "gates.v"], folder, "gates", waves=True)
        assert gate_ticks == ticks and gate_answers == answers, f"{name}: the gates differ"
        return {
            "ticks": ticks, "answers": answers,
            "logic": report["utilization"]["TRELLIS_COMB"]["used"],
            "bits": report["utilization"]["TRELLIS_FF"]["used"],
            "mhz": min(c["achieved"] for c in report["fmax"].values()),
            "gates": sum(cells.values()) - storage, "storage": storage,
            "flips": count_flips(folder / "gates.vcd"),
        }
    finally:
        for path in folder.iterdir():
            path.unlink()
        folder.rmdir()


if __name__ == "__main__":
    BUILD.mkdir(exist_ok=True)
    names = [OURS, PICO, FAST, SMALL]
    with ThreadPoolExecutor(3) as pool:
        results = dict(zip(names, pool.map(measure, names)))
    assert len({r["answers"] for r in results.values()}) == 1, "the answers differ"

    def row(label, values, form=","):
        print(f"{label:<28}" + "".join(f"{format(v, form):>12}" for v in values))

    each = list(results.values())
    print("All four gave exactly the same answers, also as basic logic gates.\n")
    print(f"{'Ticks for each job':<28}" + "".join(f"{n:>12}" for n in names))
    for i, job in enumerate(JOBS):
        row("  " + job, [r["ticks"][i] for r in each])
    print("\nSize")
    row("  FPGA logic", [r["logic"] for r in each])
    row("  FPGA storage bits", [r["bits"] for r in each])
    row("  Basic logic gates", [r["gates"] for r in each])
    row("  Storage, with registers", [r["storage"] for r in each])
    print("\nEstimates")
    row("  Top speed (MHz)", [r["mhz"] for r in each], ".0f")
    row("  All jobs at top speed (us)", [sum(r["ticks"]) / r["mhz"] for r in each], ".0f")
    row("  Wire changes, all jobs", [r["flips"] for r in each])
    row("  Clock pulses to storage", [r["storage"] * sum(r["ticks"]) for r in each])
    print("\nWire changes and clock pulses both use energy, so fewer is better. Short\n"
          "glitches inside a tick are not counted.")
