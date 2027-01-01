"""Runs the Verilog chip from Python, so the two versions can be compared."""
import os
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
PROJECT = HERE.parent
TOOLS = PROJECT / "tools" / "oss-cad-suite"
BUILD = HERE / "build"
DESIGN = [HERE / name for name in ("chip.v", "control.v", "grid.v", "calculator.v",
                                   "memory.v")]


def run_tool(*command, cwd=PROJECT):
    """Run one of the chip design tools and return what it printed."""
    if not TOOLS.exists():
        raise FileNotFoundError("OSS CAD Suite is missing. The README explains how to get it.")
    temporary = PROJECT / ".tmp"
    temporary.mkdir(exist_ok=True)
    paths = [str(TOOLS / "bin"), str(TOOLS / "lib"), os.environ["PATH"]]
    environment = dict(os.environ, PATH=os.pathsep.join(paths), TEMP=str(temporary),
                       TMP=str(temporary), YOSYSHQ_ROOT=str(TOOLS) + os.sep)
    program = TOOLS / "bin" / (command[0] + (".exe" if os.name == "nt" else ""))
    result = subprocess.run([program, *map(str, command[1:])], env=environment,
                            capture_output=True, text=True, cwd=cwd)
    if result.returncode:
        raise RuntimeError(f"{command[0]} failed ({result.returncode}):\n{result.stdout[-3000:]}{result.stderr[-3000:]}")
    return result.stdout + result.stderr


class VerilogChip:
    """The Verilog chip in a simulator. Works like chip.Machine."""

    def __init__(self, grid_size=4, memory_bytes=1024, program_words=64, gates=None):
        """gates: a file with the circuits made by Yosys, to test those instead."""
        self.n, self.memory_bytes = grid_size, memory_bytes
        self.program_words = program_words
        BUILD.mkdir(exist_ok=True)
        kind = "gates" if gates else "chip"
        self.simulator = BUILD / f"{kind}_{grid_size}_{memory_bytes}_{program_words}.vvp"
        run_tool("iverilog", "-g2005", "-Wall", "-Wno-timescale", "-s", "test_chip",
                 *(["-DGATES"] if gates else []),
                 f"-Ptest_chip.N={grid_size}", f"-Ptest_chip.MEMORY_BYTES={memory_bytes}",
                 f"-Ptest_chip.PROGRAM_WORDS={program_words}", "-o", self.simulator,
                 HERE / "test_chip.v", *([gates] if gates else DESIGN))

    def run(self, program, data, position=0, limit=10_000_000, waves=None):
        """data: the bytes in memory at the start.

        Returns (bytes in memory at the end, ticks, whether the chip hit an error).
        """
        n = self.n
        if len(program) > self.program_words:
            raise ValueError("the program is too long for this chip")
        data = np.asarray(data, dtype=np.uint8)
        if data.size != self.memory_bytes:
            raise ValueError(f"data must have {self.memory_bytes} bytes")
        # Unused program lines get an unknown command, so running into them stops.
        program = list(program) + [0xF0000000] * (self.program_words - len(program))
        with tempfile.TemporaryDirectory(dir=BUILD) as folder:
            folder = Path(folder).relative_to(PROJECT)
            (PROJECT / folder / "program.hex").write_text(
                "\n".join(f"{word:08x}" for word in program))
            # The first byte in memory is the lowest one in each word.
            rows = data.reshape(-1, n)[:, ::-1]
            (PROJECT / folder / "data.hex").write_text(
                "\n".join(row.tobytes().hex() for row in rows))
            names = {k: (folder / f"{k}.hex").as_posix() for k in ("program", "data", "answer")}
            output = run_tool("vvp", "-n", self.simulator,
                              *(f"+{k}={v}" for k, v in names.items()),
                              f"+position={position}", f"+limit={limit}",
                              *([f"+waves={waves}"] if waves else []))
            result = re.search(r"RESULT done=(.) error=(.) ticks=(\d+)", output)
            if not result or result[1] != "1":
                raise RuntimeError(f"the chip did not finish:\n{output[-2000:]}")
            text = (PROJECT / names["answer"]).read_text().split()
        if any(set(word) - set("0123456789abcdef") for word in text):
            raise RuntimeError("the chip's memory contains unknown values")
        answer = np.frombuffer(bytes.fromhex("".join(text)), np.uint8)
        return answer.reshape(-1, n)[:, ::-1].reshape(-1), int(result[3]), result[2] == "1"
