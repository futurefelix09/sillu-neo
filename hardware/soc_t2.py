"""Builds Sillu Neo and runs it in a simulator.

T2Board is the chip with any program, AI model, shapes and pictures in its memories.
T2Chip is the chip that reads a digit and then draws that many spinning cubes.
"""
import re
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from chip.engine import for_fast_engine
from chip.ram import Ram, times
from graphics.gpu import DEPTH_TOP, Gpu, turning
from graphics.pictures import Pictures
from graphics.shapes import cube

from . import turbo
from .graphics import CLEAR, DRAW, STOP, picture_files, rgb, shape_words
from .graphics import DESIGN as GRAPHICS_DESIGN
from .pocket import translate
from .soc import SocChip
from .verilog import BUILD, HERE, PROJECT, run_tool

T2_DESIGN = [HERE / name for name in ("soc_t2.v", "serial.v", "fast_processor.v", "fast_engine.v", "screen.v", "sound.v", "flash.v", "ram.v", "flow.v", "helper.v")]
T2_DESIGN += GRAPHICS_DESIGN
AI_COMMANDS = 64
MOST_CUBES = 9
MONITOR = {"SEEN_X": 800, "FRONT_X": 40, "SYNC_X": 128, "BACK_X": 88,     # 800x600 dots, 60 times a second
           "SEEN_Y": 600, "FRONT_Y": 1, "SYNC_Y": 4, "BACK_Y": 23}
NORMAL = (12, 14, 34), (44, 52, 92)     # background colours, top and bottom
UNSURE = (70, 8, 12), (150, 30, 30)
CUBE = cube()
OWN_WORDS = 1024
# Sillu Neo at its full size: an 800x600 screen, 32 painters, two pictures in memory, four teams of 64
# multipliers for AI, more than 7 MB of memory, and 2 GB of RAM in a chip next to it. It is much too
# big for a cheap FPGA board. Made in a modern factory (28 nm) it could have a clock of about 400 MHz.
# That is an estimate: its longest chain has 57 gates, for about 35 picoseconds each.
# T2Board(..., **FULL) builds it. Without that, it is the light version: the same circuits, but
# 320x240, 8 painters, one picture, 16 multipliers and about 0.4 MB, which could fit on one.
FULL = dict(size=(800, 600), painters=32, kept=2, together=16, teams=4, own_words=16384, graphics_words=65536,
            memory_bytes=65536, weight_bytes=1 << 20, commands=256, ram_mb=2048,
            mhz=400)


def places(count):
    """Where to put this many cubes: rows of up to three, further away if there are more."""
    rows = [3] * (count // 3) + [count % 3] * (count % 3 > 0)
    away = {1: 5.4, 2: 7.5, 3: 9.5}.get(count, 10.5 if count < 7 else 13.0)
    return [((i - (n - 1) / 2) * 3.0, ((len(rows) - 1) / 2 - r) * 3.0, away)
            for r, n in enumerate(rows) for i in range(n)]


def film(count, frames):
    """The turn of the cubes in each picture of the film."""
    return [turning(25, 360 * frame / frames, 0) for frame in range(frames)]


def python_picture(answer, frame, frames, size, painters):
    """What the chip should draw, made by the Python version."""
    gpu = Gpu(*size, painters)
    count = 0 if answer == "?" else int(answer)
    gpu.clear(*(UNSURE if answer == "?" else NORMAL))
    for place in places(count):
        gpu.draw(CUBE, film(count, frames)[frame], place)
    return gpu


class T2Board:
    """program: words for the processor's memory. graphics: words for the graphics memory.
    model: a translated AI model, or None. pictures: to glue onto triangles.
    ram_mb: megabytes of RAM outside the chip, up to 2048. With it, a model may need more than
    weight_bytes. It is then in the RAM at ram_at. ram: other contents, a Ram. mhz: the RAM's times
    are counted in ticks of such a clock."""

    fit_on_fpga = SocChip.fit_on_fpga
    _hex = SocChip._hex

    def __init__(self, name, program, graphics, model=None, pictures=None, size=(160, 120),
                 painters=8, ticks_per_bit=None, own_words=1024, graphics_words=1024,
                 memory_bytes=1024, weight_bytes=64, monitor=None, kept=1, together=4, commands=AI_COMMANDS,
                 ram_mb=0, ram_at=0, ram=None, mhz=40, teams=1):
        ticks_per_bit = ticks_per_bit or 8 * (mhz // 40)        # 5 million bits a second
        self.name, self.size, self.painters, self.ticks_per_bit = name, size, painters, ticks_per_bit
        self.folder, self.design = BUILD / name, T2_DESIGN
        self.folder.mkdir(parents=True, exist_ok=True)
        if mhz % 40:
            raise ValueError("the clock must be 40, 80, 120... MHz, because a monitor needs 40")
        self.mhz, self.slow = mhz, mhz // 40
        self.ram, self.ram_at = (ram or Ram(ram_mb, mhz)) if ram_mb else None, ram_at
        if model and ram_mb and not getattr(model, "in_ram", False):
            model = for_fast_engine(model, together, weight_bytes, self.ram, ram_at)
        model = model and for_fast_engine(model, together)
        self.together, self.model = together, model
        # At least as much room as this model needs. T2 without the loader has exactly that.
        big = together > 4
        self.memory_bytes = max(model.machine.size, memory_bytes if big else 0) if model else memory_bytes
        weights = model.machine.weights[:model.machine.weight_bytes] if model else np.zeros(weight_bytes, dtype=np.uint8)
        if model and big:
            weights = np.pad(weights, (0, max(weight_bytes - len(weights), 0)))
        weights = weights.view("<u4").reshape(-1, together)
        self.monitor = monitor or MONITOR
        self._write_ram()
        pictures = pictures or Pictures()
        dots, colours = picture_files(pictures, self.folder)
        files = {"FIRMWARE_FILE": self._hex("firmware", [int(w) & 0xFFFFFFFF for w in program], own_words, 0),
                 "GRAPHICS_FILE": self._hex("graphics", [int(w) & 0xFFFFFFFF for w in graphics],
                                            graphics_words, 0),
                 "PROGRAM_FILE": self._hex("program", list(model.program) if model else [], commands, 0),
                 "WEIGHTS": [self._hex(f"weights_{i:x}", bank.tolist(), len(bank), 0) for i, bank in enumerate(weights.T)][0][:-5],
                 "DOTS_FILE": dots, "COLOURS_FILE": colours}
        for t in range(1, teams):           # the notebooks of the other teams are empty
            for i in range(together):
                self._hex(f"weights_{i:x}_{t}", [], len(weights), 0)
        x, y, z = Gpu(*size, painters).light.tolist()
        self.settings = {
            "MEMORY_BYTES": self.memory_bytes, "WEIGHT_BYTES": weights.nbytes, "TICKS_PER_BIT": ticks_per_bit, "SLOW": self.slow,
            "WIDTH": size[0], "HEIGHT": size[1], "PAINTERS": painters, "WORDS": graphics_words,
            "OWN_WORDS": own_words, "PICTURES": len(pictures.dots), "KEPT": kept,
            "TOGETHER": together, "TEAMS": teams, "COMMANDS": commands, "RAM_MB": ram_mb,
            "LIGHT_X": x, "LIGHT_Y": y, "LIGHT_Z": z, **self.monitor}
        settings = ",\n        ".join([f".{k}({v})" for k, v in self.settings.items()]
                                      + [f'.{k}("{v}")' for k, v in files.items()])
        self.board = self.folder / "board.v"
        self.board.write_text(f"""// Made by hardware/soc_t2.py
module board (input wire clk, input wire reset, input wire serial_in,
              output wire serial_out, output wire stuck, input wire screen_on,
              output wire [15:0] screen_colour, output wire screen_next_line, screen_next_picture, screen_seen,
              output wire speaker, flash_select, flash_clock, flash_out, flash_talk, input wire [3:0] flash_in,
              output wire ram_ask, ram_write, ram_mine, ram_half, output wire [30:2] ram_at, output wire [31:0] ram_out,
              input wire ram_ready, ram_answer, ram_answer_mine, input wire [511:0] ram_in);
    soc_t2 #(
        {settings}
    ) system (.clk(clk), .reset(reset), .serial_in(serial_in),
              .serial_out(serial_out), .stuck(stuck), .screen_on(screen_on),
              .screen_colour(screen_colour), .screen_next_line(screen_next_line),
              .screen_next_picture(screen_next_picture), .screen_seen(screen_seen), .speaker(speaker),
              .flash_select(flash_select), .flash_clock(flash_clock), .flash_out(flash_out), .flash_talk(flash_talk), .flash_in(flash_in),
              .ram_ask(ram_ask), .ram_write(ram_write), .ram_mine(ram_mine), .ram_half(ram_half), .ram_at(ram_at), .ram_out(ram_out),
              .ram_ready(ram_ready), .ram_answer(ram_answer), .ram_answer_mine(ram_answer_mine),
              {", ".join(f".ram_in_{i}(ram_in[{64 * i} +: 64])" for i in range(8))});
endmodule
""")

    def _write_ram(self):
        """What is in the RAM when the simulation starts: one block of bytes."""
        info, contents = self.folder / "ram.txt", self.folder / "ram.bin"
        info.unlink(missing_ok=True)
        if self.ram:
            chunks = sorted(self.ram.chunks)
            self.ram_first = chunks[0] << 20 if chunks else 0
            size = (chunks[-1] + 1 << 20) - self.ram_first if chunks else 0
            if size > 1 << 28:
                raise ValueError("the first contents of the RAM must lie close together")
            contents.write_bytes(self.ram.read(self.ram_first, size).tobytes())
            info.write_text(" ".join(map(str, (self.ram.size >> 20, 4 * self.together, *times(self.ram.mhz), self.ram_first))))

    threads = 1             # how many share the work of the fast simulator
    use_c = None            # with a C compiler or not. None: if there is one

    def turbo(self):
        """The fast simulator for a chip of this size. Returns the start of its command."""
        name = "t2_" + "_".join(str(v) for k, v in self.settings.items() if k[:5] != "LIGHT" and k not in MONITOR)
        if self.monitor != MONITOR:
            name += f"_monitor_{self.monitor['SEEN_X']}_{self.monitor['SEEN_Y']}"

        name += f"_{self.threads}_threads" * (self.threads > 1) + "_plain" * (self.use_c is False)
        program = turbo.build(T2_DESIGN, "soc_t2", HERE / "turbo_t2.cs", name, ("drawing.done", "drawing.now", "drawing.side", "new_note", "note_voice", "note"),
                              self.settings, self.threads, "drawing.", self.use_c,
                              stops=("drawing.done", "new_note", "serial_out", "stuck") + ("ram_ask",) * bool(self.ram))
        return [str(program), self.folder.relative_to(PROJECT).as_posix(), *map(str, self.size),
                str(self.painters), f"{self.ticks_per_bit}/{self.slow}"]

    def talk(self, sent, size, answers, fast=True, **more):
        """Returns ([(answer, ticks until it came)], [ticks to draw], [pictures as (depth, colour)])."""
        result = self.connected(sent, size, answers, fast, **more)
        return result.said, result.drawn, result.seen

    def connected(self, sent, size, answers, fast=True, flash=None, screen=False, listen=False, rest=0,
                  choose=()):
        """Send bytes, "size" at a time, and listen to this many answers each time. Returns
        something with:  said: [(answer, ticks until it came)]    drawn: [ticks to draw]
            seen: [pictures as (depth, colour)]    notes: [(voice, note)]
            shown: what the screen showed    loud: how loud the speaker was in each 1024 ticks

        flash: contents of the flash chip. screen, listen: connect a screen or a loudspeaker.
        rest: ticks to wait at the end. choose: answers to the loader's questions (see loader.py)."""
        with tempfile.TemporaryDirectory(dir=self.folder) as folder:
            folder = Path(folder)
            here = folder.relative_to(PROJECT).as_posix()
            (folder / "bytes.hex").write_text("\n".join(f"{p:02x}" for p in sent))
            if flash is not None:
                (folder / "flash.bin").write_bytes(flash)
                (folder / "flash.hex").write_text("\n".join(f"{b:02x}" for b in flash))
            if fast:
                result = subprocess.run([*self.turbo(), "talk", f"{here}/bytes.hex", str(size), str(answers),
                                         f"{here}/film.raw", f"{here}/flash.bin" if flash is not None else "-",
                                         f"{here}/screen.raw" if screen else "-",
                                         f"{here}/sound.raw" if listen else "-", str(rest),
                                         str(self.monitor["SEEN_X"] * self.monitor["SEEN_Y"]), *map(str, choose)],
                                        capture_output=True, text=True, cwd=PROJECT)
                output = result.stdout + result.stderr
            else:
                settings = {"PICTURES": len(sent) // size, "PIXELS": size, "FRAMES": answers - 1,
                            "TICKS_PER_BIT": self.ticks_per_bit, "PAINTERS": self.painters, "KEPT": self.settings["KEPT"], "SLOW": self.slow}
                more = []
                if self.ram:            # Icarus only has the first megabytes that are used
                    mhz, wait, every, rest_ = times(self.ram.mhz)
                    contents = np.fromfile(self.folder / "ram.bin", dtype="<u4")
                    settings |= {"ROW": 4 * self.together, "MHZ": mhz, "WAIT": wait, "EVERY": every, "REST": rest_,
                                 "BASE": self.ram_first, "RAM_WORDS": max(len(contents), 1 << 18)}
                    (folder / "ram.hex").write_text("\n".join(f"{w:08x}" for w in contents.tolist()) or "0")
                    more = [f"+ram={here}/ram.hex"]
                run_tool("iverilog", "-g2005", "-s", "test_t2",
                         *(f"-Ptest_t2.{k}={v}" for k, v in settings.items()),
                         "-o", folder / "t2.vvp", HERE / "test_t2.v", HERE / "test_ram.v", self.board, *T2_DESIGN)
                output = run_tool("vvp", "-n", folder / "t2.vvp", f"+pictures={here}/bytes.hex",
                                  f"+folder={here}", *more, f"+screen={int(screen)}", f"+listen={int(listen)}", f"+rest={rest}", f"+choices={len(choose)}",
                                  "+choose=" + "".join(f"{c:02x}" for c in reversed(choose or [0])),
                                  *([f"+flash={here}/flash.hex"] if flash is not None else []))
            said = [(a, int(t)) for a, t in re.findall(r"ANSWER (.) ticks=(\d+)", output)]
            if "PROBLEM" in output or not said:
                raise RuntimeError(output[-1000:])
            drawn = [int(t) for t in re.findall(r"DRAWN ticks=(\d+)", output)]
            if fast:
                raw = np.fromfile(folder / "film.raw", dtype="<u4").reshape(-1, self.size[1], self.size[0])
            else:
                raw = [self._banks(folder, i) for i in range(len(drawn))]
            dots = self._shown(folder, "screen", fast) if screen else np.array([])
            seen_dots = dots.reshape(-1, self.monitor["SEEN_Y"], self.monitor["SEEN_X"]) if screen else None
            loud = self._shown(folder, "sound", fast) if listen else None
            notes = [(int(v), int(n)) for v, n in re.findall(r"NOTE (\d+) +(\d+)", output)]
            seen = [(words >> 16 & DEPTH_TOP, words & 0xFFFF)
                                 for words in np.array(raw, dtype=np.int64)]
            return SimpleNamespace(said=said, drawn=drawn, seen=seen, notes=notes, shown=seen_dots, loud=loud)

    @staticmethod
    def _shown(folder, name, fast):
        if fast:
            return np.fromfile(folder / f"{name}.raw", dtype="<u2").astype(int)
        return np.array([int(w, 16) for w in (folder / f"{name}.hex").read_text().split()])

    def _banks(self, folder, number):
        """The picture that Icarus saved. What was not painted in it is background."""
        def words(name):
            text = (folder / f"drawn_{number}_{name}.hex").read_text()
            return np.array([int(w, 16) if "x" not in w else 0 for w in re.sub(r"//.*", "", text).split()])
        *stamps, now = words("stamps").tolist()
        groups = np.stack([words(f"depths_{k}") << 16 | words(f"pixels_{k}") for k in range(self.painters)], axis=1)
        fades = np.repeat(words("fades"), self.size[0] // self.painters)[:, None]
        return np.where(np.array(stamps)[:, None] == now, groups, fades).reshape(self.size[1], self.size[0])


class T2Chip(T2Board):
    """model: made by compile_model (like for SocChip) or an ImageModel, with 10 outputs.
    unsure: if the best two scores are closer than this, the answer is "?".
    frames: pictures drawn for each answer. firmware: words of another program to run."""

    def __init__(self, model, name="t2", ticks_per_bit=32, unsure=0, size=(160, 120),
                 painters=8, frames=24, firmware=None, **more):
        self.pixels, self.frames = model.sizes[0], frames
        if model.sizes[-1] != 10:
            raise ValueError("this chip counts cubes, so the model needs 10 outputs")
        if self.pixels % 4:
            raise ValueError("this chip needs a model with a multiple of 4 inputs")
        if more.get("ram_mb"):              # so that a big model goes there
            more["ram"] = Ram(more["ram_mb"], more.get("mhz", 40))
            model = for_fast_engine(model, 4, more["weight_bytes"], more["ram"], more.get("ram_at", 0))
        model = for_fast_engine(model)

        # The graphics memory: one drawing command per cube, then tables and the cube itself.
        shape_at = 3 + 17 * MOST_CUBES + 1
        shape, middle = shape_words(CUBE, shape_at)
        turns_at = shape_at + len(shape)
        words = [CLEAR, *map(rgb, NORMAL)]
        for _ in range(MOST_CUBES):
            words += [DRAW, shape_at, len(CUBE[0]), middle, len(CUBE[2])] + [0] * 12
        words += [STOP, *shape]
        words += [w for turn in film(0, frames) for w in turn.reshape(-1).tolist()]
        places_at = len(words)
        words += [round(p * 4096) for count in range(1, MOST_CUBES + 1)
                  for place in places(count) for p in place]
        side = round(self.pixels**0.5)
        names = {"FOLDED": int(hasattr(model, "windows")), "SIDE": side, "PICTURE_WORDS": self.pixels // 4,
                 "UNSURE": unsure, "SCORES": model.places[-1] // 4, "MOST_CUBES": MOST_CUBES,
                 "FRAMES": frames, "TURNS": turns_at, "PLACES": places_at,
                 "NORMAL_TOP": rgb(NORMAL[0]), "NORMAL_BOTTOM": rgb(NORMAL[1]),
                 "UNSURE_TOP": rgb(UNSURE[0]), "UNSURE_BOTTOM": rgb(UNSURE[1])}
        if firmware is None:
            firmware, _ = translate((HERE / "see_and_draw.py").read_text(), names, room=OWN_WORDS)
        super().__init__(name, firmware, words, model, size=size, painters=painters,
                         ticks_per_bit=ticks_per_bit, own_words=OWN_WORDS, **more)

    def read(self, pictures, fast=True):
        """Send pictures one at a time. Returns, for each, a dictionary with the answer,
        the ticks until the answer, the ticks to draw each picture, and the pictures
        that were drawn as (depth, colour). fast=False uses Icarus, the slow simulator."""
        pictures = np.asarray(pictures)
        said, drawn, seen = self.talk(pictures.reshape(-1).tolist(), pictures.shape[1], self.frames + 1, fast)
        results = []
        for i, start in enumerate(range(0, len(said), self.frames + 1)):
            answer, ticks = said[start]
            these = slice(i * self.frames, (i + 1) * self.frames)
            results.append({"answer": answer, "ticks": ticks,
                            "dots": "".join(a for a, _ in said[start + 1:start + 1 + self.frames]),
                            "draw_ticks": drawn[these], "pictures": seen[these]})
        return results
