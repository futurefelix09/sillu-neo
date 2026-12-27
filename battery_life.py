"""Estimates how long the battery of a whole meter reader box would last.

    python battery_life.py

Nothing here is measured: no box exists yet. Each figure says where it comes from.
"Datasheet": the maker's figure, seen in a search result. "Guess": our own.
"""
import math

DAY = 24 * 3600
VOLTS = 3.6
BIG_BATTERY, SMALL_BATTERY = 19.0, 2.6  # amp-hours. Lithium D cell (seller) and AA cell (guess)
TRUST_YEARS = 10  # batteries and boxes age, so do not promise more than this

CHIP_MJ = 8 * 136e-6    # 8 digits, from run_meter.py: an estimate for a factory-made chip
CHIP_SAFETY = 10        # guess: that estimate leaves out the clock and leakage
LOAD_MJ = 0.4           # guess: read the 49 KB model from a memory chip, 10 ms
CAMERA_MW = 4           # datasheet: Himax HM01B0 stays under 2 mW. Doubled for its helper parts
RECEIVE_MW = 4.6 * VOLTS  # datasheet: Semtech SX1262, listening for a reply
SEND_MA = {14: 28, 22: 118}  # datasheet: SX1262, sending with normal and full strength
MESSAGE_BYTES = 23      # 10 for the reading, 13 that LoRaWAN always adds

# sleep_ua: whole box asleep. light: milliwatts and seconds. spread: LoRa setting, higher
# reaches further but takes longer. control: a small controller that runs everything.
# usable: share of the battery left after cold, ageing and voltage changes. fade: lost per year.
CASES = {  # all guesses
    "good": dict(sleep_ua=2, light_mw=60, light_s=0.2, spread=7, power=14, sends=1,
                 control_mj=2, usable=0.85, fade=0.01),
    "normal": dict(sleep_ua=5, light_mw=60, light_s=0.5, spread=10, power=14, sends=1,
                   control_mj=5, usable=0.70, fade=0.02),
    "bad": dict(sleep_ua=20, light_mw=120, light_s=1.0, spread=12, power=22, sends=2,
                control_mj=20, usable=0.50, fade=0.03),
}


def air_time(spread, size=MESSAGE_BYTES):
    """Seconds to send one LoRa message (Semtech's formula, 125 kHz, normal LoRaWAN settings)."""
    symbol = 2 ** spread / 125_000
    slow = 1 if spread >= 11 else 0
    blocks = math.ceil((8 * size - 4 * spread + 28 + 16) / (4 * (spread - 2 * slow)))
    return (8 + 4.25 + 8 + max(blocks, 0) * 5) * symbol


def one_reading(case):
    """Millijoules for one photo, reading and message, split by part."""
    radio = air_time(case["spread"]) * SEND_MA[case["power"]] * VOLTS + 0.1 * RECEIVE_MW
    return {"light": case["light_mw"] * case["light_s"],
            "camera": CAMERA_MW * (case["light_s"] + 0.3),
            "controller": case["control_mj"],
            "our chip": CHIP_MJ * CHIP_SAFETY + LOAD_MJ,
            "radio": radio * case["sends"]}


def years(reading_mj, sleep_mw, readings, case, amp_hours=BIG_BATTERY):
    """Battery life. The battery also loses a little by itself."""
    full = amp_hours * VOLTS * 3600 * case["usable"]  # joules
    per_day = (reading_mj * readings + sleep_mw * DAY) / 1000
    return full / (per_day * 365 + full * case["fade"])


def sleep_mw(case):
    return case["sleep_ua"] * VOLTS / 1000


def as_years(value):
    return f"over {TRUST_YEARS} years" if value > TRUST_YEARS else (
        f"{value:.1f} years" if value >= 1 else f"{value * 365:.0f} days")


if __name__ == "__main__":
    normal = CASES["normal"]
    parts = one_reading(normal)
    day = {name: mj * 24 for name, mj in parts.items()} | {"sleeping": sleep_mw(normal) * DAY}
    print("Normal case, one reading an hour. Energy in one day:\n")
    for name, mj in sorted(day.items(), key=lambda item: -item[1]):
        print(f"  {name:<11}{mj / 1000:>7.3f} J{100 * mj / sum(day.values()):>7.1f}%")

    print("\nBattery life (all estimates; the bare sum is in brackets):\n")
    print(f"  {'':<8}{'Readings a day':<16}{'Big D battery':<26}Small AA battery")
    for name, case in CASES.items():
        for readings in (1, 24, 96):
            lives = [years(sum(one_reading(case).values()), sleep_mw(case), readings, case, size)
                     for size in (BIG_BATTERY, SMALL_BATTERY)]
            texts = [f"{as_years(life)} ({life:.1f})" for life in lives]
            print(f"  {name:<8}{readings:<16}{texts[0]:<26}{texts[1]}")

    # The same box with another "brain". One reading an hour, normal case, big battery.
    others = sum(mj for name, mj in parts.items() if name != "our chip")
    no_control = others - parts["controller"]
    asleep = sleep_mw(normal)
    print("\nSame box, other brains (one reading an hour, normal case, big battery):\n")
    for name, reading, sleep in (
            ("Our chip, made in a factory", others + parts["our chip"], asleep),
            # Guess: 390,000 multiplies, 2 clock ticks each, 0.36 nJ a tick
            ("Cheap microcontroller, no AI chip", others + 390_000 * 2 * 0.36e-6, asleep),
            # Guess: 0.25 W for 0.5 s, mostly loading the design
            ("Our chip on an FPGA, off between", others + 250 * 0.5, asleep),
            # Seller's page, not checked: 77 mA at 1.1 V, doing nothing
            ("Our chip on an FPGA, always on", others, 77 * 1.1),
            # Articles: tuned start 1.5 J. Guess: 2 J more for the work
            ("Raspberry Pi, specially tuned, off between", no_control + 3500, asleep),
            # Articles: 30 s start. Guess: 1 W
            ("Raspberry Pi, normal start, off between", no_control + 30_000, asleep),
            # Articles: 0.6 W doing nothing
            ("Raspberry Pi, always on", no_control, 600)):
        life = years(reading, sleep, 24, normal)
        print(f"  {name:<45}{as_years(life):<15}({life:.2f})")
