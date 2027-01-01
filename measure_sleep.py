"""Counts how much of Sillu Neo really sleeps while it waits, plays a game or writes stories.

    python measure_sleep.py          the full chip (about two minutes)
    python measure_sleep.py light    the light chip, without stories

A storage bit uses power each time it gets a clock, also if its number stays the same. So
whatever has no work should get no clock. Turbo runs the real circuits and counts, in every
tick, how many bits get one, and how many bits really change.

The milliwatts are an estimate for a chip that nobody has made: the costs of the open SkyWater
130 nm factory (see measure_power.py), scaled to 28 nm. They are only for the clocks: not
for calculating, memories, the RAM chip, or the power that leaks away all the time.
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

from hardware import turbo
from hardware.soc_t2 import FULL, T2_DESIGN
from hardware.verilog import BUILD, PROJECT, run_tool

HOST = PROJECT / "hardware" / "turbo_t2.cs"
SEEN = ("drawing.done", "drawing.now", "drawing.side", "new_note", "note_voice", "note")
# Picojoules for one storage bit and its part of the clock's wires, in one tick: 0.067 to 0.13 at
# 130 nm and 1.8 volts. At 28 nm the parts are about 5 times smaller and need half the volts.
LOW, HIGH = 0.067 / 5 / 4, 0.13 / 5 / 4


class Count(turbo.Design):
    """The fast simulator, which also counts clocks and changes between two ticks."""

    def __init__(self, module, switches):
        self.switches, self.stored = switches, set()
        super().__init__(module)
        self.stored = {place for place, _ in self.registers}
        self.stops = ("drawing.done", "new_note", "serial_out", "stuck", *(["ram_ask"] if "ram_ask" in self.outputs else []))
        for i in range(0, len(switches), 64):       # so that they are always calculated
            self.outputs[f"switches_{i}"] = switches[i:i + 64]

    def at_change(self, place, new):
        return f"Chip.N[{place}]+=Chip.Ones({new}^s[{place}]);" if place in self.stored else ""

    def at_ready(self):
        return "".join(f"x={self.value(self.switches[i:i + 64])};while(x!=0){{"
                       f"Chip.A[{i}+Index[((x&(0UL-x))*0x03f79d71b4cb0a89UL)>>58]]++;x&=x-1;}}"
                       for i in range(0, len(self.switches), 64))

    def source(self, *a, **k):
        text = super().source(*a, **k).replace("public long Ticks;", f"""public long Ticks;
public static long Ones(ulong x){{long n=0;while(x!=0){{n++;x&=x-1;}}return n;}}
public static long[] A=new long[{len(self.switches) + 64}],N=new long[{len(self.words)}];
static long From=long.Parse(Environment.GetEnvironmentVariable("FROM")),To=long.Parse(Environment.GetEnvironmentVariable("TO"));
void Count(){{if(Ticks==From){{Array.Clear(A,0,A.Length);Array.Clear(N,0,N.Length);}}
if(Ticks==To){{using(var w=new System.IO.StreamWriter(Environment.GetEnvironmentVariable("COUNTS"))){{
w.WriteLine(string.Join(" ",A));w.WriteLine(string.Join(" ",N));}}Environment.Exit(0);}}}}""")
        return text.replace("P0.Tick();Ticks++;", "P0.Tick();Ticks++;Count();")


def _switches(module):
    """Find what switches the clock of each storage bit, and make all of them plain registers for
    Turbo. Returns (the switches, [(name, bits, number of its switch or None, its first wire)])."""
    names = {}
    for name, net in module["netnames"].items():
        for bit in net["bits"]:                     # the best name: a real one, and short
            if bit not in names or (net["hide_name"], len(name)) < (names[bit][0], len(names[bit][1])):
                names[bit] = net["hide_name"], name
    free = [1 + max(b for net in module["netnames"].values() for b in net["bits"] if not isinstance(b, str))]
    cells, known, switches, registers = module["cells"], {}, {}, []

    def make(kind, width=1, **wires):
        """A new cell. Returns its output. The same question gets the same cell."""
        key = kind, str(wires)
        if key not in known:
            out = list(range(free[0], free[0] + width))
            free[0] += width
            cells[f"new {len(known)}"] = {"type": kind, "connections": {**wires, "Y": out},
                                          "parameters": {"WIDTH": f"{width:b}", "A_SIGNED": "0", "B_SIGNED": "0"}}
            known[key] = out
        return known[key]

    for name, cell in list(cells.items()):
        kind, c, p = cell["type"], cell["connections"], cell["parameters"]
        if kind not in ("$dff", "$dffe", "$sdff", "$sdffe", "$sdffce"):
            continue
        switch = c.pop("EN", None)
        if switch and int(p.pop("EN_POLARITY"), 2) == 0:
            switch = make("$logic_not", A=switch)
        if "SRST" in c:                             # a reset needs the clock too
            reset, number = c.pop("SRST"), list(p.pop("SRST_VALUE").replace("x", "0")[::-1])
            if int(p.pop("SRST_POLARITY"), 2) == 0:
                reset = make("$logic_not", A=reset)
            c["D"] = make("$mux", len(c["D"]), A=c["D"], B=number, S=reset)
            if kind == "$sdffe":
                switch = make("$or", A=switch, B=reset)
        if switch:
            c["D"] = make("$mux", len(c["D"]), A=c["Q"], B=c["D"], S=switch)
            switch = switches.setdefault(switch[0], len(switches))
        cell["type"] = "$dff"
        registers.append((names[c["Q"][0]][1], len(c["Q"]), switch, c["Q"][0]))
    return list(switches), registers


def build(settings, files=T2_DESIGN):
    """Returns (the simulator that counts, its storage)."""
    folder = BUILD / "sleep"
    folder.mkdir(parents=True, exist_ok=True)
    texts = b"".join(Path(f).read_bytes() for f in (*files, HOST, turbo.__file__, __file__))
    name = hashlib.sha256(texts + repr(settings).encode()).hexdigest()[:12]
    program, about = folder / f"{name}.exe", folder / f"{name}.json"
    if about.exists():
        return program, json.loads(about.read_text())
    with tempfile.TemporaryDirectory(dir=folder) as own:
        netlist, source = Path(own) / "netlist.json", Path(own) / "chip.cs"
        listed = " ".join(Path(f).relative_to(PROJECT).as_posix() for f in files)
        chosen = "".join(f"chparam -set {k} 32'sd{v & 0xFFFFFFFF} soc_t2; " for k, v in settings.items())
        # The painters' little boxes (9 numbers each) would be normal storage, not a memory.
        run_tool("yosys", "-q", "-p", f"read_verilog {listed}; {chosen}hierarchy -check -top soc_t2; proc; flatten; "
                 "opt -full; wreduce; peepopt; opt_dff; opt_clean; memory_collect; opt_clean; "
                 "memory_map t:$mem_v2 r:SIZE=9 %i; setundef -zero -undriven; opt; opt_dff; opt_clean; "
                 f"write_json {netlist.relative_to(PROJECT).as_posix()}")
        module = json.loads(netlist.read_text())["modules"]["soc_t2"]
        for wire in SEEN:
            module["ports"][wire] = {"direction": "output", "bits": module["netnames"][wire]["bits"]}
        switches, registers = _switches(module)
        design = Count(module, switches)
        source.write_text(design.source())
        turbo.compile_csharp([source, HOST], program)
    about.write_text(json.dumps([len(switches), [(n, b, s, design.home[q][0]) for n, b, s, q in registers]]))
    return program, json.loads(about.read_text())


def part_of(name):
    """Which part of the chip this storage belongs to."""
    name = re.sub(r"\[\d+\]", "", name).split(".")
    inner = len(name) > 1 and re.match(r"the_|team$|helpers$|smart$", name[1])
    return "connections" if len(name) == 1 else ".".join(name[:2]) if inner else name[0]


def count(board, sent, first, ticks, stories=0, files=T2_DESIGN):
    """Run this chip, and count from tick "first". Returns something with, for an average tick:
        clocked, changed: {part: bits}      bits: {part: how many it has}      switches: how many
        teams: {number: clocked bits of this AI team}"""
    program, (switches, registers) = build(board.settings, files)
    with tempfile.TemporaryDirectory(dir=board.folder) as folder:
        here, counts = Path(folder).relative_to(PROJECT).as_posix(), Path(folder) / "counts.txt"
        (Path(folder) / "bytes.hex").write_text("\n".join(f"{b:02x}" for b in sent))
        job = ["tell", f"{here}/bytes.hex", stories] if stories else [
            "talk", f"{here}/bytes.hex", 1, 1, f"{here}/film.raw", "-", "-", "-", 0 if len(sent) > 1 else first + ticks + 10, 0]
        result = subprocess.run([str(program), *board.turbo()[1:], *map(str, job)], cwd=PROJECT, text=True, capture_output=True,
                                env=dict(os.environ, FROM=str(first), TO=str(first + ticks), COUNTS=str(counts)))
        if not counts.exists():
            raise RuntimeError("it stopped too early: " + (result.stdout + result.stderr)[-500:])
        on, flips = (list(map(int, line.split())) for line in counts.read_text().splitlines())
    clocked, changed, bits, places = defaultdict(float), defaultdict(float), defaultdict(int), {}
    teams = defaultdict(float)
    for name, width, switch, place in registers:
        part = part_of(name)
        bits[part] += width
        clocked[part] += width * (1 if switch is None else on[switch] / ticks)
        places[place] = part
        if team := re.match(r"engine\.team\[(\d+)\]", name):
            teams[int(team[1])] += width * (1 if switch is None else on[switch] / ticks)
    for place, part in places.items():
        changed[part] += flips[place] / ticks
    return SimpleNamespace(clocked=clocked, changed=changed, bits=bits, switches=switches, teams=teams)


def jobs(light):
    """(what it does, the chip, bytes to send, first tick, ticks, stories)"""
    from games import Run
    game = Run() if light else Run(**FULL)
    found = [("waiting", game, [0], 60000, 20000, 0), ("playing SILLU RUN", game, [0, 16, 32] + [0] * 200, 60000, 30000, 0)]
    if not light:
        from tell_story import story_chip
        for n in (1, 4):
            chip, pieces = story_chip(name=f"sleep_{n}")
            request = chip._request([pieces.encode(o) for o in ("Once", "Lily", "Tom", "The")[:n]], 30, [1, 2, 3, 4][:n])
            found.append((f"writing {n} stor{'ies' if n > 1 else 'y'}", chip, request, 400000, 700000, n))
    return found


if __name__ == "__main__":
    for name, chip, *job in jobs("light" in sys.argv):
        result = count(chip, *job)
        clocked, every = sum(result.clocked.values()), sum(result.bits.values())
        # Each switch takes about as much as one storage bit, in every tick.
        low, high = ((clocked + result.switches) * cost * 1e-12 * chip.mhz * 1e6 * 1e3 for cost in (LOW, HIGH))
        print(f"\n{name}, {chip.mhz} MHz: {clocked:,.0f} of {every:,} bits get a clock ({100 * clocked / every:.1f}%), "
              f"{sum(result.changed.values()):,.0f} change.\n"
              f"With {result.switches:,} switches, the clocks take about {low:.1f} to {high:.1f} mW (estimate)")
        for part, n in sorted(result.clocked.items(), key=lambda x: -x[1])[:5]:
            print(f"    {part:22}{n:9,.1f} of {result.bits[part]:7,}")
