# Sillu Neo

**A complete Indian-designed chip: processor, 3D graphics, AI engine and its own screen and sound. It plays games, reads handwriting and writes stories, all by itself.**

![The chip's own AI plays SILLU RUN. Every pixel is drawn by the chip's circuits](docs/run.gif)

Sillu Neo is a full system on a chip (SoC), designed from scratch in Verilog, the language real chips are designed in. What you see above is not a normal PC game. The chip's **processor** runs the game, its **graphics part** draws every pixel, and its **AI engine** is the player. Here the chip runs in a simulator that follows its circuits tick by tick, on a normal PC, for free.

## The big numbers

| | |
|---|---|
| **4,670** | word pieces a second, writing four AI stories at the same time |
| **15 million** | weights in the language model that it runs on its own |
| **102 billion** | AI multiplications a second at full speed, from 256 multipliers |
| **Over 25,000** | pictures of our 3D game a second at 800x600, if a screen could keep up |
| **99.55%** | of 10,000 handwritten digits read correctly |
| **32** | pixel painters working side by side |
| **2 GB** | of RAM, next to more than 7 MB of memory inside the chip |
| **99%** | of the clock work switched off while the chip waits |
| **232** | automatic tests, all passing |

Speeds are estimates for a chip made in a 28 nm factory with a 400 MHz clock. The work itself is counted in simulation, tick by tick.

## What it can do

### Draw 3D worlds and play games

| ![SILLU BRICKS](docs/bricks.gif) | ![A 3D scene](docs/scene.gif) |
|---|---|

- Real 3D: depth, light, and pictures glued onto shapes, such as wood, roads and trees
- Two games, sound with four voices, and a real 800x600 monitor signal, 60 pictures a second
- The AI engine can take over the controls and play the game itself
- A console that loads its games from a flash chip

### Write stories

Give it an opening, and it continues the story. The 15-million-weight language model runs completely on the chip: it thinks, picks each next word and sends the letters.

**The sharing trick:** for four stories, the weights come from the RAM only once, and four AI teams use them together. That makes four stories **3.3x faster** in total than writing them one after another.

**The shelf trick:** the chip knows 13,592 words. Scoring all of them for every next word was 40% of all RAM traffic. Now the words stand in groups of 64, like books on shelves. A small trained guide says which shelves look promising, and only those are scored: about 32 of 213. In a test with 4,560 new words it still found the best one 99.9% of the time. One story now needs a third less data from the RAM.

### See and answer

![It reads a 7, then draws 7 cubes](docs/sees_and_draws.gif)

It reads a handwritten digit with AI, then draws that many spinning cubes. If it is not sure, it says `?` instead of guessing. When it did answer, it was wrong on only 10 of 10,000 test digits.

### Learn your job

Everything from our first chip, [Sillu-T1](https://github.com/futurefelix09/sillu-t1), is inside too. Train it on your own pictures or sensor readings in about a minute, then get the chip files for your own version. See [Train it on your own data](#train-it-on-your-own-data).

## Why it is special

- **One chip, every job.** Processor, graphics, AI, memory, screen and sound were designed together, so a game can use all of them at once.
- **It skips useless work.** Multiplying by zero changes nothing, so the AI engine jumps over the zeros.
- **It sleeps in parts.** The drawing part sleeps while a story is written, and the AI part sleeps during a game. While waiting, 78 of about 64,000 storage bits get a clock. Before, it was 10,734.
- **Smart fetching.** It asks the RAM for the next weights before they are needed, and only for those that will be used.
- **Two sizes from one design.** The full version, and a light one with 320x240 pixels, designed to fit on a large FPGA, a chip you can rewire.
- **Games in Python.** Write a game in Pocket Python, our small version of Python, and our own translator turns it into instructions for the chip.
- **Our own fast simulator.** Turbo turns the circuits into a quick program, so you can play on the simulated chip.
- **Checked hard.** The circuits must give exactly the same numbers as a second version in Python. We also plant mistakes on purpose to see if the tests catch them.

## Sillu Neo next to Sillu-T1

[Sillu-T1](https://github.com/futurefelix09/sillu-t1) was our first chip: small, and made to recognise things. Neo is the big step after it.

### In words

| | Sillu-T1 | Sillu Neo |
|---|---|---|
| **What it is** | A small AI chip that recognises things | A whole computer on one chip |
| **Best for** | Meters, sensors, sorting | Games, 3D, stories and reading pictures |
| **Processor** | Does one instruction in two steps | Works like an assembly line, and can multiply |
| **3D graphics** | No | Yes, with depth, light and pictures on shapes |
| **Games** | No | Two, and its AI can play one by itself |
| **Stories** | Only in a bigger version, in Python | In the chip's own circuits, four at a time |
| **Screen and sound** | No, it answers over one wire | A real monitor signal, and four voices |
| **Outside memory** | None | RAM, and a flash chip with games |
| **Skips multiplying by zero** | Yes | Yes, and it does not even fetch the weights from RAM |
| **Sleeping** | Rests while it waits | Each big part sleeps by itself |
| **Learns from your data** | Yes | Yes, with the T1 design inside this project |

### In numbers

| | Sillu-T1 | Sillu Neo | Change |
|---|---|---|---|
| **AI multipliers** | 16 | 256 | 16x |
| **Clock** | 47 MHz, on a small FPGA | 400 MHz, as a 28 nm chip | 8.5x |
| **AI multiplications a second** | 0.75 billion | 102 billion | 136x |
| **Memory inside** | about 54 KB, as a digit reader | more than 7 MB | over 130x |
| **RAM** | 0 | 2 GB | new |
| **Biggest AI model run in the circuits** | about 52,600 weights | 15 million weights | about 290x |
| **Digits read correctly** | 98.9% | 99.55% | less than half the mistakes |
| **Ticks for a simple instruction** | 2 | 1 | 2x |
| **Pixel painters** | 0 | 32 | new |
| **Picture size** | none | 800x600 | new |
| **Story pieces a second, in the circuits** | 0 | 4,670 | new |
| **Automatic tests** | 75 | 232 | 3x |

Clocks and speeds are estimates. The two clocks are for different kinds of chip, so part of the speed-up comes from the factory, not only from the design. T1 is still the better choice when a chip must be tiny.

## What is inside

| Part | Full version | Light version |
|---|---|---|
| Processor | our own 32-bit RISC-V | the same |
| Graphics | 32 painters, 800x600 | 8 painters, 320x240 |
| AI engine | 4 teams of 64 multipliers | 16 multipliers |
| Memory inside | more than 7 MB | about 0.4 MB |
| RAM | 2 GB, in its own chip with two lanes | none needed |
| Clock | 400 MHz (estimate for 28 nm) | 40 MHz |

## Download it

1. Press the green **Code** button on this page, then **Download ZIP**. Unzip it.
2. Install [Python](https://www.python.org/downloads/) 3.11 or newer.
3. Open a terminal in the unzipped folder and run:

```powershell
python -m pip install -r requirements.txt
```

4. To run the circuits, get the free [OSS CAD Suite](https://github.com/YosysHQ/oss-cad-suite-build/releases), about 2 GB. Unpack it so that `tools/oss-cad-suite/bin` exists. Training on your own data works without it.

Built and tested on Windows 11 with Python 3.13. The fast simulator uses the C# compiler that is part of Windows. With [llvm-mingw](https://github.com/mstorsjo/llvm-mingw/releases) unpacked in `tools/llvm-mingw`, the full chip runs faster.

## Play and try

```powershell
python play.py run light
python play.py bricks light
python tell_story.py "Lily found a magic drum"
python tell_story.py "Tom had" "Lily saw" "A dog" "The sun"
python run_t2.py
python draw_3d.py
```

- In SILLU RUN, use the arrows, space to start, and **P** to let the chip's AI play.
- Leave out `light` for the full 800x600 chip. The first start takes a minute or two, because the circuits are translated first.
- The stories download a model (61 MB) the first time, and `run_t2.py` downloads handwriting pictures (12 MB).

Count and check for yourself:

```powershell
python measure_sleep.py
python measure_power.py
python -m unittest discover -s tests
```

All tests together take more than half an hour on a normal PC.

## Train it on your own data

Make one folder for each answer, and put pictures in them:

```text
my_data/leaves/
    healthy/   photo1.jpg  photo2.jpg ...
    sick/      photo1.jpg  photo2.jpg ...
```

```powershell
python sillu.py train my_data/leaves
python sillu.py ask leaves new_photo.jpg
python sillu.py build leaves
```

- The last line makes the Verilog files for your own small chip (the T1 design), in `my_chips/leaves/verilog`.
- It also learns from sensor readings in a `.csv` table: column names in the first line, the answer in the last column.
- Use hundreds of examples for each answer. The minimum is 10.
- No data of your own yet? `python sillu.py example` makes practice pictures.
- Your data stays on your PC. Nothing is uploaded.

## Look inside

- `hardware/soc_t2.v`: the whole chip. T2 was its working name, so some files are still called that.
- `hardware/fast_processor.v`: the processor
- `hardware/fast_engine.v`, `flow.v`, `helper.v`: the AI engine, smart fetching, and the extra maths for language
- `hardware/graphics/`: the 3D graphics part
- `hardware/screen.v`, `sound.v`, `flash.v`, `ram.v`: the parts that talk to the world outside
- `games/`: the games, in Pocket Python
- `hardware/turbo.py`: the fast simulator
- [CHIP.md](CHIP.md) and [METER.md](METER.md): the first chip, T1, and its water meter reader

## What comes next

Sillu Neo is a complete design, running in simulation. Next come bigger AI models, and one day a real board.

## Licence

[MIT](LICENSE): use it, change it, share it and sell it. Just keep the licence text with it. Work by others, listed below, keeps its own licence.

## Made by others

- Story model: `stories15M` and its word list, by Andrej Karpathy (llama2.c), trained on TinyStories
- Digit pictures: MNIST
- Water meter photos: *badger model 55 water-meter drum digits dataset*, Three, 2026 (CC BY 4.0), cropped and shrunk by us: https://huggingface.co/datasets/S3CUR/badger-55-watermeter
- PicoRV32, used only to check and compare our own processor: by Claire Xenia Wolf (ISC licence, in `hardware/others/picorv32.v`), commit `ef203c2`

RISC-V is an open standard, and many ideas inside (painters side by side, 8-bit weights, parts that sleep) are well known. The design and code that join them were written for this project, with help from Claude, an AI assistant.
