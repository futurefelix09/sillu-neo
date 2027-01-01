"""Estimates the power of Sillu Neo's graphics part, as if it were a real 130 nm chip.

    python measure_power.py          (one to two minutes)
    python measure_power.py small    160x120 pixels instead of 320x240

1. Yosys turns the circuits into plain gates.
2. Turbo runs those gates while they draw real pictures, and counts every flip of every wire.
3. Each flip costs energy. The costs are the published ones of the open SkyWater 130 nm
   factory at 1.8 V (sky130_fd_sc_hd and its 2 KB memory). Wire lengths are a guess.
4. Storage bits that keep their numbers get no clock, as chip design programs do it: one
   small switch for each group of 4 or more bits that rest together.

This is an estimate for a chip that nobody has made. LOW and HIGH show how unsure it is.
"""
import json
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from draw_3d import scene, spinning_cube
from games import GAMES, LIST_WORDS
from graphics.gpu import CLOCK_MHZ, Gpu
from graphics.pictures import Glued
from hardware import turbo
from hardware.graphics import DESIGN, HERE, VerilogGpu
from hardware.verilog import BUILD, PROJECT, run_tool

VOLTS = 1.8
FPS = 60            # pictures a second when somebody plays
# For each gate: picofarads at an input, picojoules inside for one flip, nanowatts of leakage.
GATES = {"$_NAND_": (0.0023, 0.0039, 2.1), "$_NOR_": (0.0023, 0.0039, 2.1), "$_NOT_": (0.0023, 0.0030, 2.1),
         "$_AND_": (0.0016, 0.0070, 3), "$_OR_": (0.0016, 0.0070, 3), "$_XOR_": (0.0044, 0.0082, 4.3),
         "$_XNOR_": (0.0044, 0.0082, 4.3), "$_MUX_": (0.0023, 0.0097, 4)}
STORAGE = 0.0017, 0.015, 8.4        # one storage bit, when what it stores changes
STORAGE_CLOCK = 0.0178 + 0.0227     # one storage bit, every tick, even if nothing changes
CLOCK_PIN = 0.0018
MEMORY = 2 * 13.8                   # one look into, or change of, a 2 KB memory, 32 bits wide
MEMORY_LEAK = 17.7e3                # nanowatts for 2 KB
# Guesses: wire for each place it goes to (pF), extra flips while a calculation settles,
# and extra for the wires that bring the clock everywhere.
# (The memory's file does not name its unit. Horowitz' 45 nm figure, scaled to 130 nm, gives
# about the same 28 pJ, so it is probably right. "memory" allows for it being off.)
LOW = dict(wire=0.003, glitch=1.0, tree=1.2, memory=0.7)
HIGH = dict(wire=0.008, glitch=1.8, tree=1.8, memory=1.4)


class Gates(turbo.Design):
    """The fast simulator for plain gates, which also counts flips. So nothing may rest."""

    rest_together = 0

    def at_change(self, place, new):
        return f"Chip.N[{place}]+=Chip.Ones({new}^s[{place}]);"

    def at_write(self, memory):
        return f"Chip.M[{memory}]++;"

    def at_ready(self):
        return "".join(f"Chip.A[{i}]+={self.value([bit])};" for i, bit in enumerate(self.switches))

    def cell(self, kind, p, c, local):
        v = {k: self.value(bits, local) for k, bits in c.items() if k not in turbo.OUTPUTS and len(bits) <= 64}
        if kind == "$hold":
            kind = "$_MUX_"
        two = {"$_AND_": "&", "$_OR_": "|", "$_XOR_": "^", "$_NAND_": "&", "$_NOR_": "|", "$_XNOR_": "^"}
        if kind in two:
            text = f"({v['A']}{two[kind]}{v['B']})"
            return f"({text}^1UL)" if kind in ("$_NAND_", "$_NOR_", "$_XNOR_") else text
        if kind == "$_NOT_":
            return f"({v['A']}^1UL)"
        if kind == "$_MUX_":
            return f"(({v['A']}&({v['S']}-1UL))|({v['B']}&(0UL-{v['S']})))"
        return super().cell(kind, p, c, local)

    def source(self):
        # Every wire must be visible, so that its flips can be counted.
        wires = list(self.home)
        for i in range(0, len(wires), 64):
            self.outputs[f"all_{i}"] = wires[i:i + 64]
        text = super().source()
        text = text.replace("public long Ticks;", f"""public long Ticks;
public static long Ones(ulong x){{long n=0;while(x!=0){{n++;x&=x-1;}}return n;}}
public static ulong[] A=new ulong[{len(self.switches) + 1}];
public static long[] N=new long[{len(self.words)}],M=new long[{len(self.memories)}];
long began=-1;bool saved;
void Save(){{saved=true;string file=Environment.GetEnvironmentVariable("FLIPS");
using(var w=new System.IO.StreamWriter(file)){{w.WriteLine(Ticks-began);
foreach(long n in N)w.WriteLine(n);foreach(long n in M)w.WriteLine(n);foreach(ulong n in A)w.WriteLine(n);}}}}""")
        # Count from the start of the first picture to its end.
        return text.replace("P0.Tick();Ticks++;}", """P0.Tick();Ticks++;if(!saved){if(began<0){if(Get_done()==0){began=Ticks;
Array.Clear(N,0,N.Length);Array.Clear(M,0,M.Length);Array.Clear(A,0,A.Length);}}else if(Get_done()!=0)Save();}}""")


def build(gpu):
    """Returns (simulator that counts, the netlist, storage bits)."""
    files = " ".join(p.relative_to(PROJECT).as_posix() for p in DESIGN)
    folder = BUILD / "power"
    folder.mkdir(parents=True, exist_ok=True)
    netlist = folder / "gates.json"
    settings = "".join(f"chparam -set {k} 32'sd{v & 0xFFFFFFFF} graphics; " for k, v in gpu._parameters().items())
    run_tool("yosys", "-q", "-p", f"read_verilog {files}; {settings}hierarchy -check -top graphics; proc; flatten; "
             "opt; wreduce; peepopt; opt_clean; alumacc; share; opt; memory_collect; opt_clean; "
             "techmap; opt; dfflegalize -cell $_DFF_P_ 01 -cell $_DFFE_PP_ 01 -mince 4; techmap; opt_expr; opt_clean; "
             "abc -g NAND,NOR,XOR,XNOR,MUX,AND,OR; opt_clean; "
             f"write_json {netlist.relative_to(PROJECT).as_posix()}")
    module = json.loads(netlist.read_text())["modules"]["graphics"]
    switches, resting = {}, {}          # wire that switches a clock on -> number; storage bit -> number
    fresh = 1 + max(b for net in module["netnames"].values() for b in net["bits"] if not isinstance(b, str))
    for name, cell in list(module["cells"].items()):
        c = cell["connections"]
        if cell["type"] == "$_DFFE_PP_":    # the simulator needs this as a choice: new or old
            module["cells"][name + " hold"] = {"type": "$hold", "parameters": {}, "connections": {
                "A": c["Q"], "B": c["D"], "S": c["E"], "Y": [fresh]}}
            resting[c["Q"][0]] = switches.setdefault(c["E"][0], len(switches))
            c["D"], fresh = [fresh], fresh + 1
        if cell["type"] in ("$_DFFE_PP_", "$_DFF_P_"):
            cell.update(type="$dff", parameters={"CLK_POLARITY": "1", "WIDTH": "1"},
                        connections={"CLK": c["C"], "D": c["D"], "Q": c["Q"]})
    turbo.BLOCK = 256       # there are many small gates
    design = Gates(module)
    design.switches = list(switches)
    design.resting = {design.home[q][0]: number for q, number in resting.items()}
    source, program = folder / "gates.cs", folder / "gates.exe"
    source.write_text(design.source())
    turbo.compile_csharp([source, HERE / "turbo_graphics.cs"], program)
    return program, design


def energy(design, flips, ticks, case, switched=True):
    """(picojoules for one picture, split by what used it; milliwatts when it only waits).
    switched: resting storage gets no clock."""
    counts, changes, on = np.split(flips, [len(design.words), len(design.words) + len(design.memories)])
    load, inside = np.zeros(len(design.words)), np.zeros(len(design.words))
    leak = 0.0

    def goes_to(bits, farads):
        for bit in bits:
            if not isinstance(bit, str):
                load[design.home[bit][0]] += farads + case["wire"]
    keeper = {}                         # wire -> which switch lets a storage bit take its number
    for kind, _, c, out in design.cells:
        if kind == "read":
            goes_to(c["ADDR"], 0.007)
            continue
        if kind == "$hold":             # part of the storage bit itself
            goes_to(c["B"], STORAGE[0])
            keeper[c["B"][0]] = design.switches.index(c["S"][0])
            continue
        farads, joules, watts = GATES[kind]
        inside[out] = joules
        leak += watts
        for name, bits in c.items():
            if name not in turbo.OUTPUTS:
                goes_to(bits, farads)
    one = (STORAGE_CLOCK + (CLOCK_PIN + case["wire"]) * VOLTS**2) * case["tree"]
    clocked, always = 0.0, 0            # storage bits x ticks with a clock; bits that never rest
    for place, d in design.registers:
        inside[place] = STORAGE[1]
        leak += STORAGE[2] * len(d)
        if place in design.resting:
            clocked += on[design.resting[place]] if switched else ticks
        else:
            goes_to(d, STORAGE[0])
            always += len(d)
    # A switch costs about as much as one storage bit, in every tick.
    always += len(design.switches) if switched else len(design.resting)
    load /= np.array(design.words)      # flips are counted for all wires of a place together
    logic = float((counts * (inside + load * VOLTS**2 / 2)).sum()) * case["glitch"]
    clock = one * (clocked + (always if switched else always - len(design.resting)) * ticks)
    memory = waiting = 0.0
    for i, m in enumerate(design.memories):
        size = m["size"] * m["width"] / 8
        # Bigger ones are made of 2 KB pieces. A narrow one moves fewer wires (a guess).
        cost = MEMORY * min(1, max(size, 128) / 2048) ** 0.5 * (0.5 + m["width"] / 64) * case["memory"]
        looks = 0
        for kind, p, c, out in design.cells:
            if kind == "read" and p["memory"] == i:
                switch = next((keeper[b] for b, home in design.home.items() if home[0] == out and b in keeper), None)
                looks += ticks if switch is None else on[switch]
                waiting += cost if switch is None else 0
        memory += cost * (looks + changes[i])
        leak += MEMORY_LEAK * max(size / 2048, 0.1)
    per_second = CLOCK_MHZ * 1e6
    waiting = (waiting + always * one) * 1e-12 * per_second + leak * 1e-9
    return {"calculating": logic, "clock": clock, "memory": memory,
            "leakage": leak * 1e-9 * ticks / per_second * 1e12}, waiting * 1e3


def game_picture(name, frame, size):
    """The drawing commands of one picture of a game. Returns (words, the Python drawing, game)."""
    game, seen = GAMES[name](size=size), []
    real = game.python_drawing
    game.python_drawing = lambda words, at: seen.append(words[at:at + LIST_WORDS] + words[LIST_WORDS:]) or real(words, at)
    gpus, _ = game.in_python([0, 48] + [0] * (frame - 1) if name == "run" else [0, 16, 16, 16] + [0] * (frame - 3))
    return seen[-1], gpus[-1], game


def peak(size, many):
    """Triangles for a speed test: (corners, depth, colour)."""
    if many:        # 300 flat ones of 50 pixels, at random places
        places = np.random.default_rng(1).integers(0, [16 * (n - 10) for n in size], (300, 2))
        return [(np.array([[0, 0], [160, 0], [0, 160]]) + at, 1000 + 60 * i, (200, 90, 30))
                for i, at in enumerate(places)]
    right, bottom = (16 * n for n in size)
    a, b, c, d = [0, 0], [right, 0], [right, bottom], [0, bottom]
    return [half for i in range(8) for half in (
        (np.array([a, b, d]), 1000 + 3000 * i, Glued(0, ((0, 0), (15, 0), (0, 15)))),
        (np.array([b, c, d]), 1000 + 3000 * i, Glued(0, ((15, 0), (15, 15), (0, 15)))))]


def picture(program, gpu, words, folder):
    """Draw it with the gates. Returns (flips, ticks, colour, depth)."""
    commands, result, flips = (Path(folder) / n for n in ("commands.hex", "result.hex", "flips.txt"))
    commands.write_text("\n".join(f"{w & 0xFFFFFFFF:08x}" for w in words + [0] * (gpu.words - len(words))))
    output = subprocess.run([str(program), str(gpu.width), str(gpu.height), *gpu._files().values(), commands, result],
                            capture_output=True, text=True, cwd=PROJECT, env=dict(os.environ, FLIPS=str(flips)))
    if "FINISHED" not in output.stdout:
        raise RuntimeError(output.stdout + output.stderr)
    ticks, *counts = map(int, flips.read_text().split())
    pixels = np.array([int(w, 16) for w in result.read_text().split()]).reshape(gpu.height, gpu.width)
    return np.array(counts, dtype=float), ticks, pixels & 0xFFFF, pixels >> 16


def all_pictures(size):
    """[(name, drawing commands, the same drawn by Python, pictures to glue)]"""
    jobs = []
    for name, frame, title in (("run", 40, "Sillu Run"), ("bricks", 20, "Sillu Bricks")):
        words, python, game = game_picture(name, frame, size)
        jobs.append((title, words, python, game.pictures))
    pictures = jobs[0][3]

    def peak_test(many):
        def draw(gpu):
            for corners, depth, colour in peak(size, many):
                gpu.triangle(corners, np.array([depth] * 3), np.array([255, 200, 150]), colour)
        return draw
    # The last two are the most it can do: big triangles over the whole screen, each nearer
    # than the last, and many small ones. Real chips state such peak figures too.
    for name, job in (("ball and ring", lambda gpu: scene(gpu, 0.1)), ("spinning cube", lambda gpu: spinning_cube(gpu, 0.1)),
                      ("peak: big glued", peak_test(False)), ("peak: small", peak_test(True))):
        circuit, python = VerilogGpu(*size, pictures=pictures), Gpu(*size, 8, pictures)
        for gpu in (circuit, python):
            gpu.clear()
            job(gpu)
        jobs.append((name, circuit.program(), python, pictures))
    return jobs


if __name__ == "__main__":
    size = (160, 120) if "small" in sys.argv else (320, 240)
    switched = "always" not in sys.argv         # always: the clock never rests, as in our first version
    jobs = all_pictures(size)
    program, design = build(VerilogGpu(*size, pictures=jobs[0][3]))
    gates = sum(kind not in ("read", "$hold") for kind, *_ in design.cells)
    print(f"{size[0]}x{size[1]}: {gates:,} gates, {len(design.registers):,} storage bits "
          f"({len(design.resting):,} can rest, with {len(design.switches)} switches), "
          f"{sum(m['size'] * m['width'] for m in design.memories) / 8192:.0f} KB of memory")
    print(f"{'Picture':<16}{'ticks':>7}{'pixels':>9}{'uJ a picture':>14}{'mW, nonstop':>13}{f'mW, {FPS}/s':>11}"
          f"{'nJ a pixel':>12}{'M pixels/s':>12}{'M tri/s':>9}   split (middle)")

    def one(job):
        name, words, python, pictures = job
        with tempfile.TemporaryDirectory(dir=BUILD) as folder:
            return job, picture(program, VerilogGpu(*size, pictures=pictures), words, folder)
    with ThreadPoolExecutor(3) as pool:
        for (name, _, python, _), (flips, ticks, colour, depth) in pool.map(one, jobs):
            if not (np.array_equal(colour, python.colour) and np.array_equal(depth, python.depth)):
                raise SystemExit(f"{name}: the gates did not draw the right picture!")
            seconds = ticks / (CLOCK_MHZ * 1e6)
            both = [energy(design, flips, ticks, case, switched) for case in (LOW, HIGH)]
            joules = [sum(e.values()) * 1e-12 for e, _ in both]
            nonstop = [j / seconds * 1e3 for j in joules]
            playing = [j * FPS * 1e3 + (1 - FPS * seconds) * wait for j, (_, wait) in zip(joules, both)]
            middle = {k: (both[0][0][k] + both[1][0][k]) / 2 for k in both[0][0]}
            every = sum(middle.values())
            print(f"{name:<16}{ticks:>7,}{python.painted:>9,}{joules[0] * 1e6:>8.1f}-{joules[1] * 1e6:<5.1f}"
                  f"{nonstop[0]:>8.1f}-{nonstop[1]:<4.0f}{playing[0]:>6.1f}-{playing[1]:<4.1f}"
                  f"{every / 1000 / python.painted:>9.2f}{python.painted / seconds / 1e6:>12.1f}"
                  f"{python.triangles / seconds / 1e6:>10.2f}    "
                  + ", ".join(f"{k} {100 * n / every:.0f}%" for k, n in middle.items()), flush=True)
    print(f"Waiting for work: {both[0][1]:.1f}-{both[1][1]:.1f} mW")
