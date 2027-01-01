"""Sillu Neo's first program: reads a digit, then draws that many spinning cubes.

It is written in Pocket Python (see hardware/pocket.py), so it runs on the chip's own
processor. NAMES in capitals are filled in by hardware/soc_t2.py.
"""


def get_picture():
    """The camera sends one row after the other."""
    if FOLDED:                          # 2x2 pixels share one place, so mix two rows
        start = 0
        for row in range(0, SIDE, 2):
            for i in range(start, start + SIDE // 2):
                pair = receive()        # rests here until a pixel arrives
                AI[i] = pair | receive() << 8
            for i in range(start, start + SIDE // 2):
                pair = receive() << 16
                AI[i] |= pair | receive() << 24
            start += SIDE // 2
    else:
        for i in range(PICTURE_WORDS):
            word = receive()
            word |= receive() << 8
            word |= receive() << 16
            AI[i] = word | receive() << 24


def problem():
    send(69)                            # "E" for error, then stop
    while True:
        pass


def answer():
    """The digit with the best score, or 10 if it is too close to call."""
    best = AI[SCORES]
    number = 0
    second = -0x80000000
    for i in range(1, 10):
        score = AI[SCORES + i]
        if score > best:
            second = best
            best = score
            number = i
        elif score > second:
            second = score
    return number if best >= second + UNSURE else 10


def place_cubes(count):
    """Fill in the drawing commands, and stop after the last cube."""
    place = PLACES + 3 * (count * (count - 1) // 2)
    at = 3
    for i in range(MOST_CUBES):
        if i == count:
            break
        GRAPHICS[at] = 2                # draw
        GRAPHICS[at + 14] = GRAPHICS[place]
        GRAPHICS[at + 15] = GRAPHICS[place + 1]
        GRAPHICS[at + 16] = GRAPHICS[place + 2]
        place += 3
        at += 17
    GRAPHICS[at] = 0                    # stop


def turn_cubes(count, turn):
    at = 8
    for i in range(count):
        for j in range(9):
            GRAPHICS[at + j] = GRAPHICS[turn + j]
        at += 17


def main():
    while True:
        get_picture()
        if lost_byte():
            problem()
        start_ai()
        if wait_for_ai() & 2:
            problem()
        number = answer()
        unsure = number == 10
        send(63 if unsure else 48 + number)     # "?" or the digit
        GRAPHICS[1] = UNSURE_TOP if unsure else NORMAL_TOP
        GRAPHICS[2] = UNSURE_BOTTOM if unsure else NORMAL_BOTTOM
        count = 0 if unsure else number
        place_cubes(count)
        for frame in range(FRAMES):
            turn_cubes(count, TURNS + 9 * frame)
            start_drawing(0)
            wait_for_drawing()
            send(46)                    # "." for each finished picture
