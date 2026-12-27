# Sillu-T1

**An open AI chip with its own processor, its own AI engine and its own language. Train it on your data in about a minute.**

Sillu-T1 is a complete AI system on a chip (SoC), designed from scratch in Verilog, the language real chips are designed in. Give it pictures or sensor readings, and it learns to recognise what you choose. Then it hands you the design files for **your own version of the chip**. All of it runs in simulation on a normal PC, for free.

## What it can do

| | |
|---|---|
| **98.9%** | of 10,000 handwritten digits read correctly. **99.5%** when it may say "not sure" |
| **323 of 323** | new photos of a real water meter read in line with the number the meter sent by radio |
| **2.3x fewer steps** | than PicoRV32, a well-known open processor, over six small jobs |
| **11.8x less energy** | per picture than our own basic design (estimate) |
| **66%** | of the multiplications skipped when reading digits, because the chip spots the zeros |
| **About 30 seconds** | to learn handwriting from 3,000 pictures on a normal PC |
| **100% match** | between the Verilog chip and the Python chip in every test |

## Why it is special

- **It learns your job.** Healthy or sick leaves, good or worn motors, hand-drawn symbols: up to 36 answers from one chip.
- **It has its own processor.** We designed a RISC-V processor for it. It finishes the six test jobs about 1.4x faster than PicoRV32, with 22% less FPGA logic (estimates). It matched PicoRV32 exactly on 200 random programs.
- **It speaks its own language.** 16 commands made for AI, and a translator that turns a trained model into chip commands by itself.
- **It is honest.** When two answers are too close, it says `?` instead of guessing. On handwriting, that cuts mistakes by more than half.
- **It writes stories.** A bigger version, in Python, runs a real language model with 15 million numbers (by Andrej Karpathy) and makes up children's stories. Estimated speed: 11,000 word pieces a second, writing 32 stories at once.
- **It is small.** The whole chip uses about a quarter of the logic on a small FPGA, a chip you can rewire, and runs at about 47 MHz (estimates).
- **It is open.** Every part is here to read, change and build on.

## Download it

1. Press the green **Code** button on this page, then **Download ZIP**. Unzip it.
2. Install [Python](https://www.python.org/downloads/) 3.11 or newer.
3. Open a terminal in the unzipped folder and run:

```powershell
python -m pip install -r requirements.txt
```

## Try it in two minutes

```powershell
python sillu.py example
python sillu.py train my_data/shapes
python sillu.py ask shapes my_data/shapes/circle/001.png
```

This makes practice pictures of circles, squares and triangles, trains the chip on them, and asks it about one picture. It should say `circle`.

## Train it on your own data

### Pictures

Make one folder for each answer, and put pictures in them:

```text
my_data/leaves/
    healthy/   photo1.jpg  photo2.jpg ...
    sick/      photo1.jpg  photo2.jpg ...
```

```powershell
python sillu.py train my_data/leaves
python sillu.py ask leaves new_photo.jpg
```

For the best results, crop close, with the thing in the middle. Pictures become 20x20 grey pixels. Add `--colour` when colour matters, or `--side 28` for more detail.

### Numbers from sensors

Make a `.csv` table (Excel can save one). The first line has the column names, and the last column has the answer:

```text
shake,noise,heat,power,answer
2.1,60.3,44.0,5.1,healthy
4.6,75.2,63.5,5.9,worn bearing
```

```powershell
python sillu.py train my_data/motor.csv
python sillu.py ask motor new_readings.csv
```

### Get the best from it

- Use hundreds of examples for each answer. The minimum is 10.
- It tests itself on examples it has never seen, and shows you the score.
- For the fairest score, test with photos from another day or place: `--test my_data/leaves_later`
- Your data stays on your PC. Nothing is uploaded.

## Get the chip files

This makes the Verilog files for the chip you trained, and checks that the Verilog chip and the Python chip give the same answers:

```powershell
python sillu.py build shapes
python sillu.py build shapes --fpga
```

The files are saved in `my_chips/shapes/verilog`. `--fpga` also checks that the chip fits on a small FPGA (a chip you can rewire), the Lattice ECP5-25F.

This step needs the free [OSS CAD Suite](https://github.com/YosysHQ/oss-cad-suite-build/releases), about 2 GB. Unpack it so that `tools/oss-cad-suite/bin` exists. Training works without it.

## Ideas to try

- Spot a failing motor or pump from its shaking and heat
- Sort seeds, leaves or fruit
- Recognise hand movements from a motion sensor
- Read the numbers on old meters and counters
- Read hand-drawn symbols or letters

## More things to run

```powershell
python run_digits.py
python run_soc.py
python write_stories.py "Lily found a magic drum"
python -m unittest discover -s tests
```

- The first two download handwriting pictures (12 MB), and the third downloads a story model (61 MB).
- `run_soc.py` needs OSS CAD Suite.
- The water meter programs need photos that are not included. [METER.md](METER.md) says where they come from. They also need `python -m pip install pyarrow`.

Built and tested on Windows with Python 3.13.

How the chip works inside, the full comparisons, and the limits: [CHIP.md](CHIP.md)

## What comes next

T1 is the first version, a working design in simulation. Next steps are trying it on a real FPGA board and reading more kinds of meters.

## Licence

[MIT](LICENSE): use it, change it, share it and sell it. Just keep the licence text with it. Work by others, listed below, keeps its own licence.

## Made by others

- Story model: `stories15M` and its word list, by Andrej Karpathy (llama2.c), trained on TinyStories
- Digit pictures: MNIST
- Water meter photos: *badger model 55 water-meter drum digits dataset*, Three, 2026 (CC BY 4.0), cropped and shrunk by us: https://huggingface.co/datasets/S3CUR/badger-55-watermeter
- PicoRV32, used only to check and compare our own processor: by Claire Xenia Wolf (ISC licence, in `hardware/others/picorv32.v`), commit `ef203c2`

RISC-V is an open standard. The ideas inside (a grid of calculators, 8-bit weights) are well known. The design and code that join them were written for this project, with help from Claude, an AI assistant.
