"""Small helpers that every game can use. Written in Pocket Python; games/__init__.py puts
this text in front of the game's own text. 4096 means 1.0, and a full turn is 256.

SHAPES, SINE and TEXTS are lists made by games/__init__.py. Letters and rows are placed as on
a screen of 160x120. DOT is the size of such a pixel on the real screen, in 1/16 pixels.
"""
KEY_LEFT = 1
KEY_RIGHT = 2
KEY_UP = 4
KEY_DOWN = 8
KEY_GO = 16
KEY_AI = 32

home = 0                        # the list of drawing commands that we are writing
at = 0                          # where the next drawing command goes
seed = 0x2A6D365
turned = [0] * 9                # how the next shape is turned
new_turn = 1                    # it is turned in another way than the shape before


def begin(top, bottom):
    """Start a new picture, with a background from one colour to another."""
    global at, new_turn
    new_turn = 1                # each list has to say it again
    p = home
    GRAPHICS[p] = 1
    GRAPHICS[p + 1] = top
    GRAPHICS[p + 2] = bottom
    at = p + 3


def finish():
    """Draw everything, and tell the screen that we are ready for new keys.

    There are two lists that take turns, like two notepads. While the graphics part draws
    one, we already write the next. start_drawing first waits for the drawing before this
    one, so after it the other list is free."""
    global home
    GRAPHICS[at] = 0
    start_drawing(home)
    home = LIST_WORDS - home
    send(46)


def straight():
    global new_turn
    new_turn = 1
    for i in range(9):
        turned[i] = 0
    turned[0] = 16384
    turned[4] = 16384
    turned[8] = 16384


def turn_x(angle):
    """Roll forwards."""
    straight()
    s = SINE[angle & 255]
    c = SINE[(angle + 64) & 255]
    turned[4] = c
    turned[5] = -s
    turned[7] = s
    turned[8] = c


def turn_y(angle):
    """Spin around."""
    straight()
    s = SINE[angle & 255]
    c = SINE[(angle + 64) & 255]
    turned[0] = c
    turned[2] = s
    turned[6] = -s
    turned[8] = c


def shape(which, x, y, away):
    """Draw a shape: x to the right, y up."""
    global at, new_turn
    p = at
    which *= 4
    if not new_turn:            # then a shorter command is enough
        GRAPHICS[p] = 6
        GRAPHICS[p + 1] = SHAPES[which]
        GRAPHICS[p + 2] = SHAPES[which + 1]
        GRAPHICS[p + 3] = SHAPES[which + 2]
        GRAPHICS[p + 4] = SHAPES[which + 3]
        GRAPHICS[p + 5] = x
        GRAPHICS[p + 6] = y
        GRAPHICS[p + 7] = away
        at = p + 8
        return
    new_turn = 0
    GRAPHICS[p] = 2
    GRAPHICS[p + 1] = SHAPES[which]
    GRAPHICS[p + 2] = SHAPES[which + 1]
    GRAPHICS[p + 3] = SHAPES[which + 2]
    GRAPHICS[p + 4] = SHAPES[which + 3]
    # Written out one by one, because a loop takes the processor much longer.
    GRAPHICS[p + 5] = turned[0]
    GRAPHICS[p + 6] = turned[1]
    GRAPHICS[p + 7] = turned[2]
    GRAPHICS[p + 8] = turned[3]
    GRAPHICS[p + 9] = turned[4]
    GRAPHICS[p + 10] = turned[5]
    GRAPHICS[p + 11] = turned[6]
    GRAPHICS[p + 12] = turned[7]
    GRAPHICS[p + 13] = turned[8]
    GRAPHICS[p + 14] = x
    GRAPHICS[p + 15] = y
    GRAPHICS[p + 16] = away
    at = p + 17


def ground(y, top, bottom):
    """A second background, from this row down, right after begin. bottom: the colour that
    it would have a whole screen further down. The first background then ends there."""
    global at
    p = at
    row = (y * DOT >> 4) << 16
    GRAPHICS[home] = row | 1
    GRAPHICS[p] = row | 5
    GRAPHICS[p + 1] = top
    GRAPHICS[p + 2] = bottom
    at = p + 3


def letter(which, x, y, size):
    """One letter with its top left corner at this pixel. size: 8 is normal."""
    global at
    p = at
    GRAPHICS[p] = LETTER_PICTURE | 7
    GRAPHICS[p + 1] = y * DOT << 16 | x * DOT
    GRAPHICS[p + 2] = size * DOT << 16 | which
    at = p + 3


def write(text, x, y, size):
    """Write one of the TEXTS."""
    while TEXTS[text] >= 0:
        if TEXTS[text] < 99:    # 99 is a space
            letter(TEXTS[text], x, y, size)
        x += size - (size >> 2)
        text += 1


def random(bits):
    """A surprising number from 0 up to 2 ** bits - 1."""
    global seed
    for i in range(bits):
        seed = seed >> 1 ^ (0x48000000 if seed & 1 else 0)
    return seed & (1 << bits) - 1
