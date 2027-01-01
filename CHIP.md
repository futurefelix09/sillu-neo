# Inside Sillu-T1

The technical details of our first chip, which is still part of this project. For Sillu Neo, start with the [README](README.md).

## The files

- `chip/grid.py`: the **cooks**, a grid of calculators that multiply and add
- `chip/memory.py`: the **store room**, which counts the time spent moving numbers
- `chip/chip.py`: the **kitchen**, which joins them and cuts big jobs into pieces
- `chip/program.py`: the **recipe language**, which turns words into 32-bit commands
- `chip/machine.py`: the chip **following a recipe** by itself
- `chip/compiler.py`: the **translator**, which turns a trained AI model into commands
- `chip/vector.py`: the **vector unit**, for maths the grid cannot do
- `chip/language.py`: runs a small language model on the chip
- `chip/small.py`: stores weights with 4 bits each, and decodes them
- `chip/energy.py`: estimates the energy a real chip would use
- `hardware/`: the small chip in **Verilog**, the language used to design real chips
- `digits/`: the handwritten digit reader
- `stories/`: reads the tiny story model
- `programs/`: recipes for the chip
- `demo.py`: compares several chip designs
- `run_program.py`: runs a recipe and shows the result
- `train_digits.py`: trains several digit readers and keeps the best balance
- `run_digits.py`: reads 10,000 test digits on the chip
- `new_models.py`: translates and runs three different AI models
- `write_stories.py`: the chip writes 16 short stories (or 32: change `STORIES`)
- `improve_chip.py`: measures each improvement to the story chip
- `run_hardware.py`: reads digits on the Verilog chip, and turns it into circuits
- `compare_processors.py`: races our processor against PicoRV32
- `run_soc.py`: the system on a chip reads digits by itself
- `train_meter.py`, `run_meter.py`, `stress_meter.py`, `run_number.py`, `label_full.py`, `run_full.py`, `meter/`: reads water meter digits, whole numbers and photos of a whole meter. Results and limits are in `METER.md`
- `battery_life.py`: estimates the battery life of a whole meter reader box
- `sillu.py`: trains the chip on your own data
- `tests/`: checks the answers against NumPy

## Translate your own model

```python
from chip import compile_model

model = compile_model([(weights1, bias1), (weights2, bias2)], examples)
scores, report = model.run(inputs)
print(model.text)  # the commands it wrote
```

- `weights` has one row per input and one column per output. PyTorch stores them the other way round, so use `layer.weight.T`.
- If inputs arrive one by one, add `one_at_a_time=True`. It gives the same scores with much less work.
- `examples` and `inputs` are rows of 8-bit whole numbers (`int8`). By default, 127 means 1.0.
- Supported: any number of fully connected layers of any size, with ReLU between them. Not yet: image layers (convolutions). Llama-style language models use `chip/language.py` instead.

## The 16 commands

The chip has 8 registers, `r0` to `r7`. Each holds one number, usually a memory address or a count.

| Command | What it does |
|---|---|
| `SET r1, 64` | Put 64 in r1 |
| `ADD r1, 4` | Add 4 to r1 (use a negative value to subtract) |
| `LOADA r1, 8` | Fetch a grid-sized block for A from address r1. Rows are 8 bytes apart |
| `LOADB r2, 8` | The same, for B |
| `MUL` | Multiply the two blocks and add the result to the totals |
| `SAVE r3, 32` | Write the totals to address r3, rows 32 bytes apart, then clear them |
| `LOOP r4, name` | Take 1 from r4. If it is still above 0, go back to `name:` |
| `STOP` | Finish |
| `SHIFT 9` | Set how much `SAVE8` shrinks numbers: divide by 2, 9 times |
| `SAVE8 r3, 128` | Like `SAVE`, but shrink each total to 0..127 so it fits in 1 byte. Negatives become 0 |
| `BIAS r4` | Start every row of totals from the numbers at address r4 |
| `STREAM 288` | Multiply 288 numbers deep without stopping. A is at r1 (rows 288 bytes apart), B is at r2 (stored in grid order) |
| `STREAM4 288` | Like `STREAM`, but B is stored with 4 bits per weight |
| `SWAP r2` | Exchange r2 with r0 |
| `ONE r1, 400` | For one input at a time: multiply 400 numbers at r1 by B at r2 (stored in grid order). It never fetches the rows of B that would be multiplied by 0. Afterwards, load A and B again before `MUL` |
| `VEC NORM, 288` | Give the vector unit a job on 288 numbers per row |

The vector unit's jobs are `NORM`, `PACK`, `KEEP`, `UNPACK`, `PLUS`, `GATE`, `ROTATE`, `ATTEND`, `CLEAR` and `BEST`. `chip/vector.py` explains each one and which registers it uses.

Text after `#` is a note for people. The chip ignores it.

## The Verilog chip

- `calculator.v`: one calculator
- `grid.v`: N x N calculators (4 x 4 by default)
- `control.v`: reads commands and runs them
- `memory.v`: on-chip memory
- `chip.v`: joins everything
- `test_chip.v`, `test_calculator.v`: test benches, for simulation only
- `verilog.py`: runs the Verilog chip from Python

It understands these commands: `SET`, `ADD`, `LOADA`, `LOADB`, `MUL`, `SAVE`, `SAVE8`, `SHIFT`, `BIAS`, `SWAP`, `LOOP`, `ONE` and `STOP`. Not yet: `STREAM`, `STREAM4` and `VEC`, so it runs the digit reader but not the story writer.

Differences from the Python chip: addresses must be multiples of the grid size, and numbers that pass 32 bits wrap around instead of stopping with an error.

Running it needs the free OSS CAD Suite. The README says how to get it. The Verilog tests are skipped without it.

## The system on a chip (SoC)

A small processor runs the AI engine, so no computer is needed to control it:

1. A picture arrives over one serial wire, one byte (0 to 127) per pixel.
2. The processor stores it and starts the AI engine.
3. It finds the two biggest scores and sends back the answer as one character (`0` to `9`, then `a` to `z`), `?` if they are too close to be sure, or `E` for an error.

While the processor waits for a pixel or for the AI engine, it rests, and memories that are not in use rest too.

- `processor.v`: our own small RISC-V processor (all of the basic RV32I instructions, two steps per instruction, no interrupts)
- `soc.v`: joins the processor, AI engine, memory and serial port
- `serial.v`: the serial port
- `firmware.txt`: the processor's program
- `firmware_meter.txt`: the processor's program for whole water meter numbers
- `riscv.py`: turns that program into numbers
- `soc.py`: builds the SoC for one AI model and simulates it
- `test_soc.v`: test bench that plays the part of a camera

`tests/test_processor.py` runs 200 random programs on our processor and on PicoRV32. Both must leave exactly the same memory. The instruction set itself is RISC-V, an open standard.

`compare_processors.py` measures both on six small jobs (estimates, in the same design tool with the same settings):

| | Ours | PicoRV32 |
|---|---|---|
| Ticks for all six jobs | 13,642 | 31,893 |
| FPGA logic | 1,215 | 1,551 |
| Wire changes for all jobs | 15.0 million | 19.5 million |
| Top speed alone | 59 MHz | 95 MHz |

PicoRV32 reaches a higher clock and has more features (interrupts, optional multiply and divide). Inside this SoC, the AI engine sets the clock, and both versions reach about 47 MHz.

Limits: it reads one picture at a time. The sender must wait for each answer before sending the next picture. If pixels go missing, it keeps waiting until it is reset. The AI model is placed in memory when the FPGA is set up; a factory-made chip would need to load it from a separate flash chip.

## What is simplified

- The chip does one thing at a time, except that `STREAM` and `VEC` fetch data while they work.
- The vector unit is simulated one job at a time, not tick by tick. Its hard maths (exp, divide, square root) is assumed to cost 10 multiply-adds.
- In the story writer, a normal computer looks up each word's numbers and picks the next word. That work is not counted.
- Every command takes 1 tick to read, plus the time for its work.
- Memory has a speed but no starting delay.
- Programs only handle whole grid-sized blocks. The translator pads other sizes with zeros.
- If a total gets too big for 32 bits, the simulator stops with an error.
- Energy uses published 45 nm costs. It leaves out leakage, the clock and passing numbers between calculators, so a real chip would use more.
- Energy for loading the weights once at start-up is not counted.
- Speeds are estimates. Chip size, power and the highest possible clock are not modelled.

## Limits

What Sillu-T1 cannot do:

- **Big jobs.** It has no image layers (convolutions), so it cannot find faces or objects in large photos. It cannot run chatbots such as ChatGPT.
- **Graphics.** It is not a GPU for games.
- **Learn by itself.** Training happens on your PC, not on the chip.
- **Promise low power.** Energy figures are estimates. For one reading an hour, a cheap microcontroller would last just as long on a battery.
- **Know when it sees something new.** It always looks for one of the answers it learned. Show a leaf reader a shoe, and it may still say "healthy".
- **Replace safety checks.** Do not use it where a mistake could hurt someone.

The PC prepares each picture (shrinking it and fixing its brightness) before the chip sees it. A real device would need to do the same. For the water meter, the PC also finds the wheels in the photo.
