"""Runs the Verilog chip, and turns it into real circuits.

    python run_hardware.py           read digits on the Verilog chip
    python run_hardware.py circuits  also turn it into circuits (about a minute)
"""
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from chip import Machine, assemble, compile_model
from digits.data import crop, load
from hardware.verilog import BUILD, DESIGN, PROJECT, VerilogChip, run_tool

GRID = 4
IMAGES = 12


def digit_program():
    """Returns (model, picture side, how close two scores are when it is unsure)."""
    saved = np.load(Path(__file__).parent / "digits" / "model.npz")
    side = int(saved["side"])
    examples = crop(load("train")[0][:2000], side)
    model = compile_model([(saved["w1"], None), (saved["w2"], None)], examples,
                          grid_size=GRID, one_at_a_time=True)
    return model, side, int(saved["unsure"])


def read_digits(model, side, size, pool):
    chip = VerilogChip(GRID, size, 64)
    images, labels = load("t10k")
    pixels = crop(images[:IMAGES], side)

    def one_picture(start):
        data = np.zeros(size, dtype=np.uint8)
        data[:model.memory_bytes] = model.machine.data
        data[:side * side] = pixels[start].view(np.uint8)
        python = Machine(GRID, bytes_per_tick=GRID, memory_bytes=size, fast=True)
        python.write(0, data)
        report = python.run(model.program)
        answer, ticks, error = chip.run(model.program, data)
        same = not error and np.array_equal(answer, python.data)
        place = model.places[-1]
        scores = answer[place:place + 4 * GRID * model.padded[-1]].copy().view(np.int32)
        return (scores[:10].argmax(), same,
                ticks, report.total_ticks)

    done = list(pool.map(one_picture, range(IMAGES)))
    print("Reading handwritten digits on the Verilog chip:")
    print("  Chip says:     ", *(d[0] for d in done))
    print("  Correct answer:", *labels[:IMAGES])
    print("  Every byte and every tick matches Python:", "yes" if all(d[1] and d[2] == d[3] for d in done) else "NO")
    ticks = sum(d[2] for d in done) / IMAGES
    print(f"  Ticks for one image: about {ticks:,.0f} (blank pixels are skipped)")
    return ticks


def logic_gates():
    """Count basic circuits, without the memories, for a chip made in a factory."""
    files = " ".join(path.relative_to(PROJECT).as_posix() for path in DESIGN)
    counts = {}
    for name in ("grid", "control"):
        out = BUILD / f"{name}.json"
        run_tool("yosys", "-q", "-p", f"read_verilog {files}; synth -flatten -top {name}; "
                 f"abc -g AND,NAND,OR,NOR,XOR,XNOR,MUX; opt_clean; "
                 f"tee -q -o {out.relative_to(PROJECT).as_posix()} stat -json")
        cells = json.loads(out.read_text())["design"]["num_cells_by_type"]
        storage = sum(v for k, v in cells.items() if "DFF" in k)
        counts[name] = sum(cells.values()) - storage, storage
    return counts


def check_circuits():
    """Simulate the circuits themselves, not the Verilog we wrote."""
    files = " ".join(path.relative_to(PROJECT).as_posix() for path in DESIGN)
    gates = BUILD / "circuits.v"
    run_tool("yosys", "-q", "-p", f"read_verilog {files}; chparam -set MEMORY_BYTES 512 chip; "
             f"synth -flatten -top chip; "
             f"write_verilog -noattr {gates.relative_to(PROJECT).as_posix()}")
    text = (Path(__file__).parent / "programs" / "multiply_8x8.txt").read_text()
    program = assemble(text.replace("STOP", "SET r1, 0\nSET r2, 128\nONE r1, 32\n"
                                    "SET r3, 256\nSAVE r3, 16\nSTOP"))
    data = np.random.default_rng(0).integers(0, 256, 512, dtype=np.uint8)
    data[:32:3] = 0  # some zeros for ONE to skip
    python = Machine(4, bytes_per_tick=4, memory_bytes=512)
    python.write(0, data)
    report = python.run(program)
    answer, ticks, error = VerilogChip(4, 512, 64, gates=gates).run(program, data)
    return not error and np.array_equal(answer, python.data) and ticks == report.total_ticks


def fit_on_fpga(memory_bytes):
    """Place the whole chip, with its memory, on a Lattice ECP5-25F FPGA."""
    files = " ".join(path.relative_to(PROJECT).as_posix() for path in DESIGN)
    design, report = BUILD / "ecp5.json", BUILD / "ecp5_report.json"
    run_tool("yosys", "-q", "-p", f"read_verilog {files}; "
             f"chparam -set MEMORY_BYTES {memory_bytes} chip; "
             f"scratchpad -set abc9.D 20000; synth_ecp5 -top chip -json {design.relative_to(PROJECT).as_posix()}")
    run_tool("nextpnr-ecp5", "--25k", "--package", "CABGA381", "--json", design,
             "--lpf-allow-unconstrained", "--freq", "50", "--timing-allow-fail",
             "--seed", "1", "--report", report)
    result = json.loads(report.read_text())
    speed = min(clock["achieved"] for clock in result["fmax"].values())
    return speed, result["utilization"]


if __name__ == "__main__":
    model, side, _ = digit_program()
    size = -(-model.memory_bytes // GRID) * GRID
    with ThreadPoolExecutor(3) as pool:  # up to 3 tools at once; slowest first
        circuits = "circuits" in sys.argv[1:]
        if circuits:
            jobs = [pool.submit(fit_on_fpga, size), pool.submit(logic_gates),
                    pool.submit(check_circuits)]
        ticks = read_digits(model, side, size, pool)
        if circuits:
            print("\nTurning the design into circuits...", flush=True)
            (speed, used), gates, checked = (job.result() for job in jobs)
    if circuits:
        for name, label in (("grid", "16 calculators"), ("control", "Command reader")):
            print(f"  {label:<15}{gates[name][0]:>7,} logic gates, {gates[name][1]:>5,} storage bits")
        print("  The circuits give the same answers as Python:", "yes" if checked else "NO")
        print("\nEstimate for a small FPGA (Lattice ECP5-25F), with the digit reader's memory:")
        for key, label in (("TRELLIS_COMB", "Logic"), ("DP16KD", "Memory blocks"),
                           ("MULT18X18D", "Multipliers")):
            part = used[key]
            print(f"  {label:<14}{part['used']:>6,} of {part['available']:,}")
        print(f"  Top speed: about {speed:.0f} MHz, which is "
              f"{speed * 1e6 / ticks:,.0f} digits per second")
