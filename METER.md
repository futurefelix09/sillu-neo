# Water meter reader: what I found (27 December 2026)

"Page" means I read the page itself. "Search" means I only saw a search summary, so check it before relying on it.

## Who already does this

| Who | What | Source |
|---|---|---|
| IIIT Hyderabad | Camera add-on for old water meters, using a Raspberry Pi. Trained on over 160,000 images from 6 places, and tested on campus for months | Search: [2022 paper](https://ieeexplore.ieee.org/document/9910524), [thesis](https://faculty.iiit.ac.in/~sachin.c/MSThesisAtIIITH/14-MS-ECE-AyushLall-Thesis_Jan2024.pdf) |
| HAC | Camera reader for existing meters. The seller claims up to 8 years on a battery | Search: [product](https://www.environmental-expert.com/products/camera-direct-reading-water-meter-system-1061811) |
| IoTize AquaMeter | Battery-powered cap with a camera, shown at CES 2026 | Search: [article](https://www.podfeet.com/blog/2026/06/ces-2026-aquameter/) |
| AI-on-the-edge | Popular open project for cheap ESP32 camera boards. Free for private use only | Page: [licence](https://github.com/jomjol/AI-on-the-edge-device) |
| AI-On-The-Edge-Cam | Ready-made board. It cost $28 and was out of stock | Page: [CNX Software](https://www.cnx-software.com/2025/06/20/ai-on-the-edge-cam-esp32-s3-board-aims-to-digitize-legacy-utility-meters/) |
| 2026 research paper | ESP32-CAM reader, about 97.2% accuracy, 194 ms per reading | Search: [paper](https://www.e3s-conferences.org/articles/e3sconf/abs/2026/41/e3sconf_aiei2026_04004/e3sconf_aiei2026_04004.html) |

I found no camera reader on sale that was made for Indian meters. That does not prove there is none.

## Is there a need in India?

From [Citizen Matters](https://citizenmatters.in/bwssb-water-meter-policy-apartments-penalty/) (page, written in 2021, so it may be out of date):

- Since May 2020, Bengaluru's rules ask for a water meter for every flat in many buildings.
- Only about 10% of the apartment federation's members had them.
- Many flats have 3 or 4 water inlets, and each needs a meter. One meter cost Rs 7,000 to 8,000.

So a clip-on reader does not help most of these flats: they have no meter to clip onto. Better first customers are places that **already have** old meters read by hand, such as campuses, hostels, layouts and city water departments.

## Photos we could use

| Photos | Licence | Notes |
|---|---|---|
| [Badger 55 drum digits](https://huggingface.co/datasets/S3CUR/badger-55-watermeter) | CC BY 4.0 | 4,548 single digits with exact turning angles, 29 MB, no login. All from **one meter** |
| [Water_Meter_Single_Digit](https://universe.roboflow.com/duy-syqat/water_meter_single_digit) | CC BY 4.0 | 5,076 images. Downloading probably needs a free account |
| [Water meter dataset](https://ieee-dataport.org/open-access/water-meter-dataset) | Creative Commons Attribution | 1,244 whole meters with their readings, 299 MB. Needs a free IEEE account |
| [jomjol digit images](https://github.com/jomjol/neural-network-digital-counter-readout) | **None stated** | About 1,300 images. Do not use without the owner's permission |

## What ours should do better

1. **Half-turned digits.** Real drums stop between two numbers. Handwriting never does this.
2. **Say "not sure"** instead of sending a wrong reading. The chip can already do this.
3. **Keep photos private.** Send only the number.
4. **Work on Indian meters**, tested with photos from India.
5. **Battery life, measured for the whole box.** The camera, light and radio will probably use far more energy than the chip, so a low-power chip alone does not make a long-lasting reader.

## First meter reader (27 December 2026, replaced by the tougher one below)

Photos: *badger model 55 water-meter drum digits dataset*. Three, 2026. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), from [Hugging Face](https://huggingface.co/datasets/S3CUR/badger-55-watermeter). We cut out the digit window and made it 10x18 pixels.

- **The answer we train on is the wheel's angle.** The digit label that comes with the photos says 8 for a clear 9 whose wheel stopped a hair early.
- **We split the photos by day.** In the split that comes with them, 368 of 454 test photos have a near-copy in training (same wheel, same angle, within an hour).
- Half-turned digits count as right if the answer is one of the two digits you can see.

Final test, 454 photos from 15 May onwards (almost all from 5 days, with few 0, 1, 2 and 6):

| | Clear digits (353) | Half-turned (101) |
|---|---|---|
| Handwriting model | 62.3% | 5.9% |
| Meter model | 100% | 100% |

With "?" switched on, it answers 95.2% of the clear digits and 26.7% of the half-turned ones, with no mistakes.

**This is one meter, so 100% does not mean it can read every meter.** Harder tests:

| Same test photos, damaged on purpose | Clear digits right |
|---|---|
| Tilted 6 / 10 degrees | 96.9% / 89.2% |
| Light / strong blur | 99.4% / 84.4% |
| Dirt patch | 85.8% |
| Bright glare spot | 55.0%, and 75 of 353 are wrong without a "?" |

A model that never saw wheel 7 reads 93.9% of its clear digits. For wheel 4 it is 97.9%.

The Verilog SoC gave the same answers as the Python chip on 24 of 24 test photos, 3,686 ticks after each photo. Finding and cutting out the window is still done by the PC, not by the chip.

## Tougher meter reader (27 December 2026, replaced by the model at the end)

It is trained on spoiled copies of the photos: tilt, blur, dirt, glare and camera noise. The model has 192 hidden numbers instead of 96 (37 KB instead of 19 KB). All settings were chosen on practice days. Same 454 test photos:

| | Clear digits right, before | After | Wrong answers with "?" on, before | After |
|---|---|---|---|---|
| As they are | 100% | 100% | 0 | 0 |
| Tilted 10 degrees | 89.2% | 99.7% | 23 | 0 |
| Strong blur | 84.4% | 100% | 11 | 0 |
| Dirt patch | 83.0% | 93.5% | 24 | 1 |
| Glare spot | 60.1% | 94.3% | 82 | 0 |
| Stripe of light * | 35.1% | 62.6% | 174 | 26 |
| Shadow on one side * | 58.1% | 76.2% | 70 | 17 |
| Water drops * | 91.5% | 96.3% | 3 | 0 |

\* never used in training. The spoiled photos are made on the PC, so real dirt and glare may behave differently. The glare test here uses other random spots than the table above, so its "before" numbers differ a little.

**The price:** it says "?" more often. On good photos it answers 82.2% of the clear digits (before: 95.2%). The rule says "?" when the best two scores are close, which also happens when a wheel has just started to turn. When the chip reads all wheels together, it can use both neighbours instead.

A model that never saw wheel 7 now reads 99.4% of its clear digits (before: 93.9%) and 94.8% of its half-turned ones (no change). For wheel 4, clear digits went from 97.9% to 99.4%. It is still the same meter and the same digit style.

The Verilog SoC gave the same answers as the Python chip on 24 of 24 photos, 6,950 ticks after each photo (before: 3,686). The estimate for the chip is 100 nJ per digit, without camera and light.

    python -I meter/prepare.py    cut out the windows (once)
    python train_meter.py         train, about 70 seconds
    python run_meter.py soc       final test, also on the Verilog SoC
    python stress_meter.py        test with spoiled photos

## Whole numbers (27 December 2026)

The numbers in this part are from the older model.

The chip now reads five wheels and sends one number, such as 04827.

**The rule:** a wheel only turns while the wheel to its right goes from 9 to 0. The real photos show this too. So the chip reads from right to left. The last wheel tells it how far the next wheel should have turned, and it picks the digit that fits that best.

Test: 2,000 numbers, put together from single-wheel photos of the 454 test photos. Settings were chosen on practice days. "Right" allows the last wheel to be read up to 0.15 of a digit early or late.

| Good photos | Without the rule | With it | Answered with "?" on | Wrong answers |
|---|---|---|---|---|
| Last wheel at 0 to 9 | 99.9% | 99.9% | 98.5% | 1 of 1,000 |
| Last wheel between 9 and 0 | 68.2% | 99.6% | 97.0% | 3 of 1,000 |

On a real meter, the last wheel is between 9 and 0 about one time in ten.

With spoiled photos, every wheel gets its own damage, which is harder than one spot on a whole meter:

| Last wheel between 9 and 0 | Right | Answered with "?" on | Wrong answers |
|---|---|---|---|
| Tilted 10 degrees | 94.0% | 89.8% | 33 of 1,000 |
| Strong blur | 97.9% | 92.6% | 5 |
| Dirt patch | 62.6% | 56.1% | 69 |
| Glare spot | 82.3% | 55.5% | 10 |
| Shadow on one side (never trained) | 18.4% | 15.9% | 89 |
| Stripe of light (never trained) | 12.3% | 11.0% | 83 |

Limits:

- The numbers are **built** from separate photos of one meter, and each photo is used many times. The next part tests real photos of the whole meter.
- Only 57 pairs of neighbouring wheels from the same real picture were available, all from practice days. The left wheel was right in all 57. The rule was needed for 1 of them.
- A computer still finds and cuts out each wheel.
- The chip does not yet compare a reading with the one before it. A meter cannot run backwards, so that could catch some wrong answers.

On the chip: our processor does the rule with 145 instructions, without multiplying. The Verilog SoC gave the same numbers as Python on 12 of 12 meters. It fits a small FPGA (Lattice ECP5-25F: 5,802 of 24,288 logic, 21 of 56 memory blocks, about 48 MHz, estimates).

    python run_number.py soc      whole numbers, also on the Verilog SoC

## Real photos of the whole meter (27 December 2026)

Same photo owner, same meter, same licence: 2,506 photos (994 MB) showing all 8 wheels.

**What we found first**

- The first four wheels are black on white. The older model got almost all of the first two wrong. We now cut out the white paper and swap black and white, and we trained again with white wheels and with larger digits.
- The photo owner's answers are not reliable before 9 May. Only 2,108 of the 2,506 answers fit the number the meter sent by radio. The radio clock and the camera clock seem to differ. For training on the white wheels, we worked out the answers from the radio number plus our own reading of the four black wheels.

**Final test: 323 photos from 15 May onwards**

| | |
|---|---|
| All 8 wheels found | 323 of 323 |
| Fits the meter's own radio number | 323 of 323 |
| Same as the owner's answer, give or take 1 | 313 of 323 |
| Answered with "?" on | 321 of 323 |
| Readings that go down over time | 0 |

In the other 10 photos the chip and the owner differ by 9 to 100. We looked at all 10, and the chip's number is the one in the photo. In 31 more photos they differ by exactly 1, mostly because the last wheel is about to reach the next digit.

**What this does and does not prove**

- The radio number is a fair check, because no AI made it. But it only gives a range, usually 100 to 200 wide, so it cannot check the last two digits. For those we have the owner's answers, which come partly from another AI, and our own eyes on the 10 photos.
- It is **one meter and one camera, on 6 days**. The camera takes a photo every few minutes, so many look alike: the 323 photos show only 76 different numbers.
- The first four digits were 0667 in every test photo, so this test says little about white wheels in general. On practice days the white wheels were 99.9% right, including 33 of 34 pictures of a 9, a digit the model never saw in white.
- The PC still finds the wheels. The number of wheels, and how many are white, are set by hand for this meter.

**What the new model costs**

| | Older model | New model |
|---|---|---|
| Memory for the model | 37 KB | 49 KB |
| Chip energy per digit (estimate) | 100 nJ | 136 nJ |
| Single good photos: clear digits answered | 82.2% | 99.7% |
| Stripe of light *: clear digits right | 62.6% | 54.7% |
| Stripe of light *: wrong answers | 26 of 454 | 62 of 454 |
| Shadow on one side *: clear digits right | 76.2% | 67.4% |
| Shadow on one side *: wrong answers | 17 of 454 | 40 of 454 |

\* never used in training. It says "?" less often, so more wrong answers get through in bad light. **Bad light is now the biggest weakness.** The box needs its own light and a cover.

The Verilog SoC gave the same 8-digit numbers as Python on 6 of 6 real meters. It still fits the small FPGA (6,177 of 24,288 logic, 27 of 56 memory blocks, about 47 MHz, estimates).

    python -I meter/prepare_full.py    find and cut out all wheels (once, about 80 seconds)
    python label_full.py               work out the training answers (once)
    python run_full.py soc             final test, also on the Verilog SoC

## Battery life of the whole box (estimate, 27 December 2026)

**Nothing here is measured, because no box exists.** Run `python battery_life.py` to see the sums. Every figure in that file says if it is from a datasheet or a guess. We only saw the datasheet figures in search results.

The box: small camera, light, small controller, our chip and a LoRa radio. It wakes up, takes one photo, sends the number and sleeps again.

| One reading an hour | Big D battery | Small AA battery |
|---|---|---|
| Good case | over 10 years | over 10 years |
| Normal case | over 10 years | over 10 years |
| Bad case (deep pit, weak signal, poor sleep) | 6.7 years | 1.1 years |

The sums give more than 10 years in many cases, but batteries and boxes age, so we do not promise more.

Where the energy goes (normal case): sleeping 45%, radio 27%, light 21%, controller 4%, camera 2%, **our chip 0.3%**.

Same box with another "brain" (one reading an hour, big battery):

| | |
|---|---|
| Our chip, made in a factory | over 10 years |
| Cheap microcontroller, no AI chip | over 10 years |
| Our chip on an FPGA, switched off between readings | over 10 years |
| Raspberry Pi, specially tuned, switched off between readings | about 5 years |
| Raspberry Pi, normal start, switched off between readings | about 8 months |
| Our chip on an FPGA, always on | about 24 days |
| Raspberry Pi, always on | about 3 days |

**What this teaches us:** for one photo an hour, our chip is not what makes the battery last. Sleeping well, a short radio message and a short flash of light do. A cheap microcontroller would last just as long.

Not checked yet:

- This camera takes much smaller photos (320 pixels wide) than the ones we tested (1,920 wide).
- The sums assume the camera is fixed, so the wheels are found once, when the box is fitted. Today the PC finds them in every photo.
- Our chip has no sleep mode yet. The sums assume its power is switched off.
- India's rules for radio strength.

Sources: [camera](https://files.waveshare.com/wiki/common/HM01B0-datasheet.pdf), [radio](https://www.semtech.com/products/wireless-rf/lora-connect/sx1262), [battery](https://il.farnell.com/eve/er34615/battery-lithium-3-6v-d/dp/1973584), [Raspberry Pi](https://www.cnx-software.com/2021/12/09/raspberry-pi-zero-2-w-power-consumption/), [FPGA](https://www.arrow.com/en/products/lfe5u-25f-6bg381i/lattice-semiconductor).
