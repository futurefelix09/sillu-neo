"""SILLU RUN: roll along the road, jump over low boxes, avoid tall ones, collect rings.

Left and right change the lane, up jumps, space starts again, and P lets the AI play.
Written in Pocket Python. It runs on the chip's processor.
"""
ROWS = 8                        # rows of things that are ready, one behind the other
SPACE = 9 * 4096                # from one row to the next
FAR = 5                         # how many rows we see
PLAYER = 21299                  # how far the ball is from the camera (5.2)
PASSED = 15000                  # things are drawn until they are this close
GROUND = -6554                  # the road is 1.6 below the camera
ROAD = 3 * 4096                 # length of a piece of road
SLOW = 1229                     # speed at the start: 0.3 per picture
FAST = 2253                     # and at the end: 0.55
EMPTY = 0
RING = 1
LOW = 2
TALL = 3

things = [0] * 24               # 8 rows with 3 lanes each
trees = [0] * 8
points = [0] * 5
seen = [0] * 12                 # what the AI sees: 48 numbers
first = 0                       # the nearest row
front = 0                       # how far away it is
speed = 0
road = 0                        # how far the road has moved
half = 0                        # which half of the road picture comes first
lane = 1
x = 0
height = 0
rise = 0
rolled = 0
over = 1
pilot = 0
last_keys = 0
clock = 0


def new_row(row, empty):
    """Fill a row. One lane is always possible."""
    safe = random(2)
    if safe == 3:
        safe = 1
    for i in range(3):
        n = random(3)
        kind = TALL if n > 3 else LOW if n > 1 else EMPTY
        if i == safe:
            kind = RING if n > 3 else LOW if n == 3 else EMPTY
        things[row * 3 + i] = EMPTY if empty else kind
    trees[row] = random(4)


def start():
    global first, front, speed, lane, x, height, rise, over
    first = 0
    front = PLAYER + SPACE
    speed = SLOW
    lane = 1
    x = 0
    height = 0
    rise = 0
    over = 0
    SOUND[0] = SOUND_START
    for i in range(ROWS):
        new_row(i, i == 0)
    for i in range(5):
        points[i] = 0


def add_points(n):
    while n > 0:
        i = 4
        while i >= 0:
            points[i] += 1
            if points[i] < 10:
                break
            points[i] = 0
            i -= 1
        n -= 1


def see(i):
    """Number i of what the AI sees is 127, not 0. Each word holds four numbers."""
    seen[i >> 2] |= 127 << (i & 3) * 8


def ask_ai():
    """Tell the AI engine what is ahead. It answers with a lane (0 to 2), or 3 for jump."""
    row = first
    away = front - PLAYER
    if away <= 0:
        row += 1
        away += SPACE
    for i in range(12):
        seen[i] = 0
    at = 0
    for i in range(3):          # three rows, three lanes, three kinds
        place = ((row + i) & 7) * 3
        for j in range(3):
            kind = things[place + j]
            if kind != EMPTY:
                see(at + kind - 1)
            at += 3
    at = 27                     # how far away the row is, and how fast we are
    while at < 39 and away > 2560:
        see(at)
        away -= 2560
        at += 1
    at = 39
    faster = speed - SLOW
    while at < 43 and faster > 0:
        see(at)
        faster -= 256
        at += 1
    see(43 + lane)
    if height == 0:
        see(46)
    for i in range(12):
        AI[i] = seen[i]
    start_ai()
    wait_for_ai()
    best = 0
    for i in range(1, 4):
        if AI[AI_ANSWERS + i] > AI[AI_ANSWERS + best]:
            best = i
    return best


def steer(keys):
    global lane, rise, pilot, last_keys
    new = keys & ~last_keys
    last_keys = keys
    if new & KEY_AI:
        pilot = not pilot
    jump = keys & KEY_UP
    if pilot and not over:
        wish = ask_ai()
        jump = wish == 3
        if wish < 3 and abs(x - (lane - 1) * 8192) < 1024:
            lane += (wish > lane) - (wish < lane)
    else:
        if new & KEY_LEFT and lane > 0:
            lane -= 1
        if new & KEY_RIGHT and lane < 2:
            lane += 1
    if jump and height == 0:
        rise = 1147             # 0.28 per picture
        SOUND[0] = SOUND_JUMP


def meet(row):
    """The ball is at a row now. What is in its lane?"""
    global over
    here = 0 if x < -4096 else 2 if x > 4096 else 1
    place = row * 3 + here
    kind = things[place]
    if kind == TALL or kind == LOW and height < 2867:
        over = 1
        SOUND[1] = SOUND_CRASH
    elif kind == RING and height < 4096:
        things[place] = EMPTY
        add_points(5)
        SOUND[1] = SOUND_RING
    if not over:
        add_points(1)


def move():
    global front, first, road, half, x, height, rise, rolled, speed
    before = front
    front -= speed
    if before > PLAYER and front <= PLAYER:
        meet(first)
    elif before + SPACE > PLAYER and front + SPACE <= PLAYER:
        meet(first + 1 & 7)
    if front < 4096:            # behind us: use this row again, far away
        new_row(first, 0)
        first = first + 1 & 7
        front += SPACE
        speed = min(speed + 16, FAST)
    road += speed
    if road >= ROAD:
        road -= ROAD
        half ^= 1
    rolled += speed >> 5
    x += max(-1434, min(1434, (lane - 1) * 8192 - x))
    if height > 0 or rise > 0:
        height += rise
        rise -= 123
        if height <= 0:
            height = 0
            rise = 0


def play_tune():
    """A new note of the tune every 8 pictures."""
    if not clock & 7:
        SOUND[2] = TUNE[clock >> 3 & 15]
        if not clock & 31:
            SOUND[3] = BASS[clock >> 5 & 3]


def draw():
    begin(SKY_TOP, SKY_BOTTOM)
    ground(64, GRASS, GRASS_NEAR)
    straight()
    for i in range(13):         # the road, in pieces that move towards us
        shape(SHAPE_ROAD + (i + half & 1), 0, GROUND, 4096 + ROAD - road + i * ROAD)
    for i in range(FAR):
        row = first + i & 7
        away = front + i * SPACE
        shape(SHAPE_TREE, -19000 - (trees[row] & 3) * 1500, GROUND, away + 9000)
        shape(SHAPE_TREE, 18000 + (trees[row] >> 2) * 1500, GROUND, away + 20000)
        for j in range(3):      # things that we passed must not block the view
            kind = things[row * 3 + j] if away > PASSED else EMPTY
            side = (j - 1) * 8192
            if kind == TALL:
                shape(SHAPE_TALL, side, GROUND + 3277, away)
            elif kind == LOW:
                shape(SHAPE_LOW, side, GROUND + 1434, away)
            elif kind == RING:
                turn_y(clock * 6)
                shape(SHAPE_RING, side, GROUND + 2867, away)
                straight()
    turn_x(rolled)
    shape(SHAPE_BALL, x, GROUND + 1843 + height, PLAYER)
    for i in range(5):
        letter(points[i], 4 + i * 7, 4, 8)
    if pilot:
        write(TEXT_PILOT, 100, 4, 8)
    if over:
        write(TEXT_TITLE, 17, 30, 16)
        write(TEXT_START, 34, 50, 8)


def main():
    global clock
    while True:
        keys = receive()        # the screen sends the keys 30 times each second
        clock += 1
        steer(keys)
        if over:
            random(1)           # so every game is different
            if keys & KEY_GO:
                start()
        else:
            move()
            play_tune()
        draw()
        finish()
