"""Runs the Verilog graphics part from Python. Works like graphics.gpu.Gpu:
clear, draw shapes, then look at the picture."""
import hashlib
import json
import os
import re
import subprocess
import tempfile
import threading
from pathlib import Path

import numpy as np

from graphics.gpu import DEPTH_TOP, MOST_CORNERS, Gpu
from graphics.pictures import Glued
from hardware.verilog import BUILD, PROJECT, run_tool

HERE = Path(__file__).parent
DESIGN = [HERE / name for name in ("graphics.v", "mover.v", "painter.v", "pictures.v", "divide.v")]
STOP, CLEAR, DRAW, FLAT = range(4)
SHORT = 4       # added to DRAW: turned like the last shape. Added to FLAT: a small piece of a picture.
                # Added to CLEAR: the ground, from a row down. That row is in the upper half of both


def pack(low, high):
    """Two 16-bit numbers in one word."""
    return (int(high) & 0xFFFF) << 16 | int(low) & 0xFFFF


def rgb(colour):
    r, g, b = map(int, colour)
    return r << 16 | g << 8 | b


def paint_word(colour, order=(0, 1, 2)):
    """The word for a triangle's colour, or for the picture that is glued onto it."""
    if not isinstance(colour, Glued):
        return rgb(colour)
    word = 1 << 31 | bool(colour.see_through) << 26 | colour.number << 24
    for i, corner in enumerate(order):
        across, down = colour.places[corner]
        word |= (down << 4 | across) << 8 * i
    return word


WRITING = threading.Lock()


def picture_files(pictures, folder):
    """Save a Pictures set for the circuits. Returns the names of the two files."""
    folder.mkdir(parents=True, exist_ok=True)
    dots, colours = folder / "dots.hex", folder / "colours.hex"
    for path, lines in ((dots, [f"{d:x}" for d in pictures.dots.reshape(-1).tolist()]),
                        (colours, [f"{rgb(c):06x}" for c in pictures.colours.reshape(-1, 3).tolist()])):
        text = "\n".join(lines)
        with WRITING:               # several drawings can use the same pictures
            if not path.exists() or path.read_text() != text:
                path.write_text(text)
    return [path.relative_to(PROJECT).as_posix() for path in (dots, colours)]


def shape_words(shape, start):
    """The words for a shape at address start. Returns (words, where the triangles begin)."""
    corners, directions, triangles, colours = shape
    if len(corners) > MOST_CORNERS:
        raise ValueError(f"a shape can have at most {MOST_CORNERS} corners")
    if abs(corners).max() > 32767:
        raise ValueError("a shape can reach at most 8 steps from its middle")
    words = []
    for (x, y, z), (nx, ny, nz) in zip(corners.tolist(), directions.tolist()):
        words += [pack(x, y), pack(z, nx), pack(ny, nz)]
    middle = start + len(words)
    for (a, b, c, *d), colour in zip(triangles.tolist(), colours):
        further = d[0] - c if d else 0          # from the third corner to the fourth, if there is one
        if not 0 <= further < 32:
            raise ValueError("the fourth corner must come soon after the third")
        words += [further << 27 | b << 18 | c << 9 | a, paint_word(colour, (0, 2, 1))]  # swapped: clockwise on the screen
    return words, middle


class VerilogGpu(Gpu):
    """Collects the commands, and draws when the picture is needed."""

    def __init__(self, width=160, height=120, words=4096, painters=8, pictures=None):
        self.words = words
        super().__init__(width, height, painters, pictures)

    def clear(self, top=(12, 14, 34), bottom=(44, 52, 92), ground=None):
        self.commands, self.shapes, self.result = [CLEAR, rgb(top), rgb(bottom)], [], None
        if ground:
            self.commands[0] |= ground[0] << 16
            self.commands += [ground[0] << 16 | SHORT | CLEAR, *map(rgb, ground[1:])]

    def draw(self, shape, turn, place):
        self.commands += [DRAW if turn is not None else DRAW | SHORT, shape, None, None, None,
                          *([] if turn is None else turn.reshape(-1).tolist()), *(round(p * 4096) for p in place)]
        self.result = None

    def triangle(self, screen, depth, bright, colour):
        d, b = depth.tolist(), bright.tolist()
        self.commands += [FLAT, *(pack(x, y) for x, y in screen.tolist()), pack(d[0], d[1]),
                          b[1] << 24 | b[0] << 16 | d[2], b[2], paint_word(colour)]
        self.result = None

    def sprite(self, x, y, size, which, number, see_through=True):
        self.commands += [1 << 31 | bool(see_through) << 26 | number << 24 | SHORT | FLAT,
                          pack(x, y), pack(which, size)]
        self.result = None

    def program(self):
        """The words for the chip's memory: commands first, then each shape once."""
        words, shapes, places = [*self.commands, STOP], [], {}
        for i, word in enumerate(words):
            if not isinstance(word, tuple):
                continue
            if id(word) not in places:
                start = len(words) + len(shapes)
                more, middle = shape_words(word, start)
                shapes += more
                places[id(word)] = start, middle
            words[i:i + 4] = [places[id(word)][0], len(word[0]), places[id(word)][1], len(word[2])]
        words += shapes
        if len(words) > self.words:
            raise ValueError(f"{len(words)} words do not fit in {self.words}")
        return words

    def _parameters(self):
        x, y, z = self.light.tolist()
        return dict(WIDTH=self.width, HEIGHT=self.height, WORDS=self.words, PAINTERS=self.painters,
                    LIGHT_X=x, LIGHT_Y=y, LIGHT_Z=z, PICTURES=len(self.pictures.dots))

    def _files(self):
        """The names of the picture files. Different pictures get different folders."""
        name = hashlib.sha256(self.pictures.dots.tobytes() + self.pictures.colours.tobytes()).hexdigest()[:12]
        return dict(zip(("DOTS_FILE", "COLOURS_FILE"), picture_files(self.pictures, BUILD / "pictures" / name)))

    def gates(self):
        """Turn the design into plain gates with Yosys. Returns the file."""
        BUILD.mkdir(exist_ok=True)
        path = BUILD / "graphics_gates.v"
        files = " ".join(p.relative_to(PROJECT).as_posix() for p in DESIGN)
        settings = " ".join(f"-set {k} 32'sd{v & 0xFFFFFFFF}" for k, v in self._parameters().items())
        settings += "".join(f' -set {k} "{v}"' for k, v in self._files().items())
        run_tool("yosys", "-q", "-p", f"read_verilog {files}; chparam {settings} graphics; "
                 "hierarchy -check -top graphics; proc; check -assert; flatten; opt; "
                 "memory -nomap; opt; techmap; opt; abc -g AND,OR,XOR,MUX; clean; "
                 f"write_verilog -noattr {path.relative_to(PROJECT).as_posix()}")
        return path

    def turbo(self):
        """Prepare the fast simulator once (see hardware/turbo.py). Returns its path."""
        from hardware import turbo
        name = f"graphics_{self.width}_{self.height}_{self.words}_{self.painters}"
        return turbo.build(DESIGN, "graphics", HERE / "turbo_graphics.cs", name,
                           settings=self._parameters())

    def build(self, gates=None):
        """Prepare Icarus, the slow but well-known simulator, once. Returns its path."""
        BUILD.mkdir(exist_ok=True)
        # The name says exactly what is in it, so tests that run at the same time never mix.
        sources = [HERE / "test_graphics.v", *([gates] if gates else DESIGN)]
        contents = b"".join(s.read_bytes() for s in sources)
        contents += repr((self._parameters(), self._files(), bool(gates))).encode()
        path = BUILD / f"graphics_{hashlib.sha256(contents).hexdigest()[:16]}.vvp"
        if path.exists():
            return path
        fresh = path.with_suffix(f".{os.getpid()}_{threading.get_ident()}")
        run_tool("iverilog", "-g2005", "-Wall", "-Wno-timescale", "-s", "test_graphics",
                 *(["-DGATES"] if gates else []),
                 *(f"-Ptest_graphics.{k}={v}" for k, v in self._parameters().items()),
                 *(f'-Ptest_graphics.{k}="{v}"' for k, v in self._files().items()),
                 "-o", fresh, *sources)
        try:
            os.replace(fresh, path)
        except OSError:                 # another build was first, and it is the same
            fresh.unlink()
        return path

    def run(self, simulator=None):
        """Draw the picture on the simulated circuits. Returns the ticks it took."""
        simulator = simulator or self.turbo()
        with tempfile.TemporaryDirectory(dir=BUILD) as folder:
            commands, result = Path(folder) / "commands.hex", Path(folder) / "result.hex"
            words = self.program()
            words += [0] * (self.words - len(words))
            commands.write_text("\n".join(f"{w & 0xFFFFFFFF:08x}" for w in words))
            if simulator.suffix == ".exe":
                output = subprocess.run([str(simulator), str(self.width), str(self.height),
                                         *self._files().values(), commands, result],
                                        capture_output=True, text=True, cwd=PROJECT)
                output = output.stdout + output.stderr
            else:
                output = run_tool("vvp", "-n", simulator,
                                  f"+commands={commands.relative_to(PROJECT).as_posix()}",
                                  f"+result={result.relative_to(PROJECT).as_posix()}")
            found = re.search(r"FINISHED ticks=(\d+)", output)
            if not found:
                raise RuntimeError(output[-1000:])
            lines = result.read_text().split()
        words = np.array([int(line, 16) for line in lines]).reshape(self.height, self.width)
        self.depth, self.colour = words >> 16 & DEPTH_TOP, words & 0xFFFF
        self.ticks, self.result = int(found[1]), True
        return self.ticks

    def fit_on_fpga(self, part="45k"):
        """Place it on a Lattice ECP5-45F, or another size. Returns (MHz, parts used)."""
        folder = BUILD / "graphics"
        folder.mkdir(parents=True, exist_ok=True)
        design, report = folder / "ecp5.json", folder / "ecp5_report.json"
        board = folder / "board.v"
        settings = ", ".join(f".{k}({v})" for k, v in self._parameters().items())
        settings += "".join(f', .{k}("{v}")' for k, v in self._files().items())
        board.write_text(f"""// Made by hardware/graphics/__init__.py
module board (input wire clk, reset, start, load, read, look, output wire done, input wire [15:0] start_at, load_address,
              input wire [31:0] load_data, output wire [31:0] loaded,
              input wire [19:0] look_address, output wire [31:0] look_pixel);
    graphics #({settings})
        chip (.clk(clk), .reset(reset), .start(start), .start_at(start_at), .done(done), .load(load), .read(read), .look(look),
              .load_address(load_address), .load_data(load_data), .loaded(loaded), .look_address(look_address), .look_pixel(look_pixel),
              .show(1'b0), .show_side(1'b0), .side(), .show_at(16'd0), .show_row(10'd0), .shown(), .shown_fresh(), .shown_background(),
              .load_dot(1'b0), .load_colour(1'b0));
endmodule
""")
        files = " ".join(p.relative_to(PROJECT).as_posix() for p in [board, *DESIGN])
        run_tool("yosys", "-q", "-p", f"read_verilog {files}; "
                 f"scratchpad -set abc9.D 20000; synth_ecp5 -top board "
                 f"-json {design.relative_to(PROJECT).as_posix()}")
        run_tool("nextpnr-ecp5", f"--{part}", "--package", "CABGA381", "--json", design,
                 "--lpf-allow-unconstrained", "--freq", "50", "--timing-allow-fail",
                 "--seed", "1", "--report", report)
        result = json.loads(report.read_text())
        return min(c["achieved"] for c in result["fmax"].values()), result["utilization"]
