"""Play a game on the simulated Sillu Neo chip. Every pixel is drawn by its real circuits.

    python play.py run        SILLU RUN: arrows, space = start, P = the chip's AI plays
    python play.py bricks     SILLU BRICKS: left and right, space = throw the ball
    python play.py console    one chip with both games: it loads them from a flash chip
    python play.py run light  a lighter chip with 320x240 pixels instead of 800x600: smoother
    python play.py run small  160x120 pixels: for a slow computer
    python play.py run film   no window: the AI plays, saved as pictures/run.gif and run.wav
    python play.py run screen no window: exactly what a monitor would show, saved as pictures/run_screen.png
    python play.py run speed  no window: only measure how fast this computer simulates it

The words can be combined, like "run light film". The window shows how fast the simulation
is, and Esc closes it. With the C compiler in tools/llvm-mingw the simulation is much faster
and needs one processor core. Without it, it uses up to three.
"""
import re
import subprocess
import sys

import numpy as np
from PIL import Image

from draw_3d import FOLDER
from games import GAMES, Console
from graphics.gpu import to_rgb
from hardware.soc_t2 import FULL
from hardware.sound import RATE, Voices, save
from hardware.turbo import threads_here
from hardware.verilog import PROJECT

FRAMES = 240


def save_sound(name, notes):
    """The sound of a game with 25 pictures a second, like its film."""
    voices, loud = Voices(), []
    for picture in range(FRAMES):
        for when, voice, word in notes:
            if when == picture:
                voices.play(voice, word)
        loud += [voices.next() for _ in range(round(RATE * (picture + 1) / 25) - len(loud))]
    FOLDER.mkdir(exist_ok=True)
    save(FOLDER / f"{name}.wav", loud)


def monitor(name, game):
    """Connect the simulated monitor, and save the last picture that it shows."""
    keys = [0, 16, 32] + [0] * 5
    dots = game.connected(keys, 1, 1, screen=True, rest=2 * 1056 * 628 * game.slow).shown[-1]
    FOLDER.mkdir(exist_ok=True)
    path = FOLDER / f"{name}_screen.png"
    Image.fromarray(to_rgb(dots)).save(path)
    print(f"Saved in {path}")


def film(name, game):
    """The AI plays SILLU RUN. In SILLU BRICKS, the bat follows the ball."""
    if name == "run":
        keys = [0] * 7 + [16, 32] + [0] * (FRAMES - 9)
    else:
        keys = []

        def follow(names):
            if len(keys) == FRAMES:
                return None
            away = names["ball_x"] - names["bat"]
            keys.append(16 if not names["flying"] else 1 if away < -900 else 2 if away > 900 else 0)
            return keys[-1]
        game.in_python(follow, draw=False)
    game.in_python(keys, draw=False)
    save_sound(name, game.notes)
    seen, drawn, ticks = game.film(keys)
    pictures = [Image.fromarray(to_rgb(colour)).resize((640, 480), Image.Resampling.NEAREST if game.size[0] < 640 else Image.Resampling.BILINEAR)
                for _, colour in seen]
    FOLDER.mkdir(exist_ok=True)
    path = FOLDER / f"{name}.gif"
    pictures[0].save(path, save_all=True, append_images=pictures[1:], duration=40, loop=0)
    each = np.mean(ticks)
    print(f"{len(seen)} pictures, {each:,.0f} ticks each. At the same time, the drawing takes {np.mean(drawn):,.0f}\n"
          f"At {game.mhz} MHz a real chip could make about {game.mhz * 1e6 / each:,.0f} pictures a second "
          f"(an estimate)\nSaved in {path}")


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in (*GAMES, "console"):
        sys.exit(__doc__)
    kind = Console if sys.argv[1] == "console" else GAMES[sys.argv[1]]
    small, light = "small" in sys.argv, "light" in sys.argv
    game = kind(size=(160, 120)) if small else kind(size=(320, 240)) if light else kind(**FULL)
    print("Building the simulator (only the first time)...", flush=True)
    game.threads = threads_here()
    command = game.turbo()
    if sys.argv[1] == "console":
        path = game.folder / "flash.bin"
        path.write_bytes(game.flash)
        menu = [text for number, g in game.games.items() for text in (str(number), g.title.split("   ")[0])]
        print("Click on the window. Left or right chooses a game, and Backspace goes back to the choice.")
        subprocess.run([*command, "play", "SILLU CONSOLE   (Backspace = another game, Esc = quit)", str(game.mhz),
                        path.relative_to(PROJECT).as_posix(), *menu], cwd=PROJECT, check=True)
    elif "speed" in sys.argv[2:]:
        done = subprocess.run([*command, "speed", "60" if small or light else "20", "0", "16", "32"], cwd=PROJECT,
                              check=True, capture_output=True, text=True).stdout
        pictures, ticks = (float(n) for n in re.findall(r"=([\d.]+)", done)[:2])
        print(f"{pictures:.1f} pictures a second, {ticks / 1e6:.2f} million chip ticks a second")
    elif "screen" in sys.argv[2:]:
        monitor(sys.argv[1], game)
    elif "film" in sys.argv[2:]:
        film(sys.argv[1], game)
    else:
        print("Click on the window and play!")
        subprocess.run([*command, "play", game.title, str(game.mhz)], cwd=PROJECT, check=True)
