"""Sillu Neo draws in 3D. The pictures are saved in the pictures folder.

    python draw_3d.py          a triangle, a spinning cube and a scene, 160x120
    python draw_3d.py big      the same at 640x480 (too big for a small FPGA's memory)
    python draw_3d.py verilog  the cube and the scene, drawn by the simulated circuits
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from graphics.gpu import CLOCK_MHZ, DEPTH_TOP, SUB, Gpu, turning
from graphics.shapes import RED, ball, cube, ring

FOLDER = Path(__file__).parent / "pictures"
FRAMES = 72


def triangle(gpu, _):
    corners = np.array([[80, 14], [138, 104], [22, 104]]) * SUB * gpu.height // 120
    gpu.triangle(corners, np.full(3, DEPTH_TOP), np.array([255, 150, 60]), RED)


CUBE, BALL, RING = cube(), ball(0.75), ring(1.55, 0.22)


def spinning_cube(gpu, turn):
    gpu.draw(CUBE, turning(25, 360 * turn, 0), (0, 0, 5.4))


def scene(gpu, turn):
    """A ball inside a ring, and a small cube that flies around both."""
    around = 2 * np.pi * turn
    gpu.draw(BALL, turning(15, -360 * turn, 0), (0, 0, 5.4))
    gpu.draw(RING, turning(28 + 12 * np.sin(around), 0, 14 * np.cos(around)), (0, 0, 5.4))
    gpu.draw(SMALL, turning(360 * turn, 720 * turn, 0),
             (2.1 * np.cos(around), 0.3 * np.sin(around), 5.4 - 2.1 * np.sin(around)))


SMALL = cube(0.32)


def verilog():
    from concurrent.futures import ThreadPoolExecutor

    from hardware.graphics import VerilogGpu
    VerilogGpu().turbo()                # build the fast simulator once

    def one(work):
        job, turn = work
        gpu, check = VerilogGpu(), Gpu()
        job(gpu, turn)
        job(check, turn)
        gpu.run()
        return gpu.picture(), gpu.ticks, int((gpu.colour != check.colour).sum())

    print("The simulated circuits are drawing.\n")
    for name, job in (("cube", spinning_cube), ("scene", scene)):
        with ThreadPoolExecutor(3) as pool:
            results = list(pool.map(one, [(job, frame / FRAMES) for frame in range(FRAMES)]))
        pictures = [Image.fromarray(r[0]).resize((640, 480), Image.Resampling.NEAREST) for r in results]
        pictures[0].save(FOLDER / f"{name}_verilog.gif", save_all=True, append_images=pictures[1:],
                         duration=50, loop=0)
        ticks = sum(r[1] for r in results) / FRAMES
        print(f"{name}: {FRAMES} pictures, {sum(r[2] for r in results)} pixels different from Python, "
              f"{ticks:,.0f} ticks each, about {CLOCK_MHZ * 1e6 / ticks:,.0f} pictures a second")
    print(f"\nSaved in {FOLDER}")


if __name__ == "__main__":
    big = "big" in sys.argv[1:]
    size, zoom = ((640, 480), 1) if big else ((160, 120), 4)
    FOLDER.mkdir(exist_ok=True)
    if "verilog" in sys.argv[1:]:
        sys.exit(verilog())
    print(f"{size[0]}x{size[1]} pixels, {Gpu(*size).memory_kb:.0f} KB of memory. Pictures a second, estimated for {CLOCK_MHZ} MHz:\n")
    print(f"{'Picture':<10}{'Triangles':>10}{'Ticks each':>12}{'1 painter':>14}{'8 painters':>14}")
    for name, job, frames in (("triangle", triangle, 1), ("cube", spinning_cube, FRAMES),
                              ("scene", scene, FRAMES)):
        speeds, pictures = [], []
        for painters in (1, 8):
            gpu, ticks = Gpu(*size, painters), 0
            for frame in range(frames):
                gpu.clear()
                job(gpu, frame / frames)
                ticks += gpu.ticks
                if painters == 1:
                    pictures.append(Image.fromarray(gpu.picture()).resize(
                        (size[0] * zoom, size[1] * zoom), Image.Resampling.NEAREST))
            speeds.append(ticks / frames)
        print(f"{name:<10}{gpu.triangles:>10}{speeds[1]:>12,.0f}"
              + "".join(f"{CLOCK_MHZ * 1e6 / s:>{w},.0f}" for s, w in zip(speeds, (14, 14))))
        path = FOLDER / f"{name}{'_big' if big else ''}.{'png' if frames == 1 else 'gif'}"
        pictures[0].save(path, **({} if frames == 1 else
                                  dict(save_all=True, append_images=pictures[1:], duration=50, loop=0)))
    print(f"\nSaved in {FOLDER}")
