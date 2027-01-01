"""Builds the Sillu-T1 system on a chip for one AI model, and runs it in a simulator."""
import json
import re
import shutil
import tempfile
from pathlib import Path

import numpy as np

from .riscv import assemble_riscv
from .verilog import BUILD, DESIGN, HERE, PROJECT, run_tool

GRID = 4
ANSWERS = "0123456789abcdefghijklmnopqrstuvwxyz"  # what the chip sends for each output
FIRMWARE_DATA = 16  # words of the processor's memory kept free for its own notes
SOC_DESIGN = DESIGN + [HERE / "soc.v", HERE / "serial.v", HERE / "processor.v",
                       HERE / "others" / "picorv32.v"]


class SocChip:
    """model: made by compile_model(..., grid_size=4, one_at_a_time=True), with 2 to
    36 outputs. It answers with one character from ANSWERS. If the best two scores are closer than unsure, the answer is "?".
    With wheels and limits (see meter/number.py) it reads whole water meters (10 outputs)."""

    def __init__(self, model, name="soc", ticks_per_bit=32, engine_program=None,
                 our_processor=True, unsure=0, wheels=1, limits=None):
        self.pixels = model.sizes[0]
        if model.n != GRID or model.batch != 1 or self.pixels % 4:
            raise ValueError("this SoC needs a 4x4 model for one picture, with a multiple of 4 inputs")
        if not 2 <= model.sizes[-1] <= len(ANSWERS) or limits is not None and model.sizes[-1] != 10:
            raise ValueError("this SoC needs 2 to 36 outputs, or 10 to read whole meters")
        if model.places[0] != 0:
            raise ValueError("the pictures must be at the start of memory")
        if limits is None and wheels != 1 or not 1 <= wheels <= FIRMWARE_DATA:
            raise ValueError("whole meters need limits, and 1 to 16 wheels")
        self.ticks_per_bit, self.wheels, self.design = ticks_per_bit, wheels, SOC_DESIGN
        self.folder = BUILD / name
        self.folder.mkdir(parents=True, exist_ok=True)

        self.memory_bytes = -(-model.memory_bytes // GRID) * GRID
        data = np.zeros(self.memory_bytes, dtype=np.uint8)
        data[:model.memory_bytes] = model.machine.data
        words = self.pixels // 4
        names = {"PICTURE_WORDS": words, "UNSURE": unsure, "ANSWERS": model.sizes[-1],
                 "SCORES": 0x20000000 + model.places[-1]}
        if limits is None:
            text = "firmware.txt"
        else:
            text = "firmware_meter.txt"
            number = 4 * (256 - FIRMWARE_DATA)  # the end of the processor's memory
            names |= {"NUMBER": number, "NUMBER_END": number + 4 * wheels}
            names |= {f"LIMIT_{i}": limit for i, limit in enumerate(limits)}
        firmware = assemble_riscv((HERE / text).read_text(), names)
        if len(firmware) > 256 - FIRMWARE_DATA:
            raise ValueError("the processor's program does not fit")
        program = list(model.program if engine_program is None else engine_program)
        self.firmware_words = len(firmware)
        files = {
            "FIRMWARE_FILE": self._hex("firmware", firmware, 256, 0),
            "PROGRAM_FILE": self._hex("program", program, 64, 0xF0000000),
            "DATA_FILE": self._hex("data", data.view("<u4").tolist(), data.size // 4, 0),
        }
        # The top of the design: only five wires leave the chip.
        settings = "".join(f',\n        .{k}("{v}")' for k, v in files.items())
        self.board = self.folder / "board.v"
        self.board.write_text(f"""// Made by hardware/soc.py
module board (input wire clk, input wire reset, input wire serial_in,
              output wire serial_out, output wire stuck);
    soc #(
        .N({GRID}), .MEMORY_BYTES({self.memory_bytes}), .TICKS_PER_BIT({ticks_per_bit}),
        .OUR_PROCESSOR({int(our_processor)}){settings}
    ) system (.clk(clk), .reset(reset), .serial_in(serial_in),
              .serial_out(serial_out), .stuck(stuck));
endmodule
""")

    def _hex(self, name, words, size, fill):
        if len(words) > size:
            raise ValueError(f"the {name} does not fit")
        path = self.folder / f"{name}.hex"
        text = "\n".join(f"{w:08x}" for w in words + [fill] * (size - len(words)))
        if not path.exists() or path.read_text() != text:   # another program may be reading it
            path.write_text(text)
        return path.relative_to(PROJECT).as_posix()

    def read(self, pictures):
        """Send pictures one at a time. Returns [(answer, ticks after the picture)]."""
        pictures = np.asarray(pictures)
        with tempfile.TemporaryDirectory(dir=self.folder) as folder:
            simulator, pixels = Path(folder) / "soc.vvp", Path(folder) / "pictures.hex"
            pixels.write_text("\n".join(f"{p:02x}" for p in pictures.reshape(-1).tolist()))
            run_tool("iverilog", "-g2005", "-s", "test_soc",
                     f"-Ptest_soc.PICTURES={len(pictures)}", f"-Ptest_soc.PIXELS={pictures.shape[1]}",
                     f"-Ptest_soc.TICKS_PER_BIT={self.ticks_per_bit}",
                     f"-Ptest_soc.WHEELS={self.wheels}", "-o", simulator,
                     HERE / "test_soc.v", self.board, *SOC_DESIGN)
            output = run_tool("vvp", "-n", simulator,
                              f"+pictures={pixels.relative_to(PROJECT).as_posix()}")
        if "PROBLEM" in output:
            raise RuntimeError(output[-1000:])
        return [(a, int(t)) for a, t in re.findall(r"ANSWER (.) ticks=(\d+)", output)]

    def read_numbers(self, meters):
        """meters: (numbers, wheels, pixels), left to right. Returns [(text, ticks)],
        with the ticks from the end of the last picture to the first digit."""
        meters = np.asarray(meters)
        if meters.shape[1] != self.wheels:
            raise ValueError(f"this SoC reads {self.wheels} wheels")
        answers = self.read(meters[:, ::-1].reshape(-1, self.pixels))
        size, results = 2 * self.wheels - 1, []  # "." after each picture but the last
        for i in range(0, len(answers), size):
            text = "".join(a for a, _ in answers[i:i + size])
            if text[:self.wheels - 1] != "." * (self.wheels - 1) or len(text) != size:
                raise RuntimeError(f"unexpected answer {text}")
            results.append((text[self.wheels - 1:], answers[i + self.wheels - 1][1]))
        return results

    def export(self, folder):
        """Copy everything a chip design tool needs into one folder."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        ours = [p for p in SOC_DESIGN if p.name != "picorv32.v"]
        for path in [*ours, HERE / "test_soc.v", *self.folder.glob("*.hex")]:
            shutil.copy(path, folder / path.name)
        here = self.folder.relative_to(PROJECT).as_posix() + "/"
        (folder / "board.v").write_text(self.board.read_text().replace(here, ""))

    def fit_on_fpga(self, part="25k"):
        """Place the whole SoC on a Lattice ECP5-25F, or a bigger one (45k, 85k).
        Returns (MHz, parts used)."""
        files = " ".join(p.relative_to(PROJECT).as_posix() for p in [self.board, *self.design])
        design, report = self.folder / "ecp5.json", self.folder / "ecp5_report.json"
        # 20000: aim for 50 MHz (20,000 ps per tick), and save space otherwise.
        run_tool("yosys", "-q", "-p", f"read_verilog {files}; "
                 f"scratchpad -set abc9.D 20000; synth_ecp5 -top board "
                 f"-json {design.relative_to(PROJECT).as_posix()}")
        run_tool("nextpnr-ecp5", f"--{part}", "--package", "CABGA381", "--json", design,
                 "--lpf-allow-unconstrained", "--freq", "50", "--timing-allow-fail",
                 "--seed", "1", "--report", report)
        result = json.loads(report.read_text())
        return min(c["achieved"] for c in result["fmax"].values()), result["utilization"]
