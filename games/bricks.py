"""SILLU BRICKS: keep the ball in the air and break all the bricks.

Left and right move the bat, space throws the ball. Written in Pocket Python.
"""
COLUMNS = 8                     # each brick is 1.0 wide and 0.5 high, with its gap
LINES = 5
MIDDLE = 38912                  # 9.5 away from the camera
BAT = -12288                    # the bat's height: -3.0
TOP = 13107                     # and the ceiling's: 3.2
SIDE = 15770                    # the ball turns around at the walls: 3.85
WALL = 1024                     # the lowest brick starts at this height

bricks = [0] * 40
points = [0] * 5
left = 0                        # bricks left
lives = 0
level = 0
bat = 0
ball_x = 0
ball_y = 0
speed_x = 0
speed_y = 0
flying = 0
rolled = 0
shake = 0


def new_wall():
    global left
    left = 40
    for i in range(40):
        bricks[i] = 1


def new_game():
    global lives, level, flying
    lives = 3
    level = 0
    flying = 0
    new_wall()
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


def hit(px, py):
    """Is there a brick here? Then break it."""
    global left, shake
    column = px + 16384 >> 12
    line = py - WALL >> 11
    if column < 0 or column >= COLUMNS or line < 0 or line >= LINES:
        return 0
    place = line * 8 + column
    if not bricks[place]:
        return 0
    bricks[place] = 0
    left -= 1
    shake = 4
    SOUND[1] = SOUND_BRICK + line * 200
    add_points(line + 1)
    return 1


def fly():
    """Move the ball a little."""
    global ball_x, ball_y, speed_x, speed_y, flying, lives
    ball_x += speed_x
    if hit(ball_x + (700 if speed_x > 0 else -700), ball_y):
        speed_x = -speed_x
        ball_x += speed_x
    if ball_x > SIDE and speed_x > 0 or ball_x < -SIDE and speed_x < 0:
        speed_x = -speed_x
    ball_y += speed_y
    if hit(ball_x, ball_y + (700 if speed_y > 0 else -700)):
        speed_y = -speed_y
        ball_y += speed_y
    if ball_y > TOP and speed_y > 0:
        speed_y = -speed_y
    if speed_y < 0 and BAT < ball_y < BAT + 1300:
        away = ball_x - bat
        if abs(away) < 4300:    # where it hits the bat decides where it goes
            speed_y = -speed_y
            speed_x = (away >> 4) + (away >> 5) + (speed_x >> 2)
            add_points(0)
            SOUND[0] = SOUND_BAT
    if ball_y < BAT - 6000:
        flying = 0
        lives -= 1
        SOUND[2] = SOUND_LOST


def move(keys):
    global bat, ball_x, ball_y, speed_x, speed_y, flying, level, rolled
    if keys & KEY_LEFT:
        bat -= 1000
    if keys & KEY_RIGHT:
        bat += 1000
    bat = max(-12700, min(12700, bat))
    if flying:
        rolled += 5
        for i in range(3):
            if flying:
                fly()
        if left == 0:
            new_wall()
            SOUND[2] = SOUND_WON
            level = min(level + 1, 5)
            flying = 0
    else:
        ball_x = bat
        ball_y = BAT + 1400
        if keys & KEY_GO:
            flying = 1
            SOUND[0] = SOUND_THROW
            speed_x = 120 + random(7)
            speed_y = 330 + level * 40


def place(which, x, y):
    """The field leans back, so things higher up are further away."""
    shape(which, x, y, MIDDLE + (y >> 3) + shake * 80)


def draw():
    global shake
    begin(SPACE_TOP, SPACE_BOTTOM)
    straight()
    if shake:
        shake -= 1
    for i in range(5):          # walls and ceiling
        place(SHAPE_WALL, -18600, -9830 + i * 5734)
        place(SHAPE_WALL, 18600, -9830 + i * 5734)
    for i in range(6):
        place(SHAPE_CEILING, -14336 + i * 5734, 15974)
    for line in range(LINES):
        for column in range(COLUMNS):
            if bricks[line * 8 + column]:
                place(SHAPE_BRICK + line, column * 4096 - 14336, WALL + 1024 + line * 2048)
    place(SHAPE_BAT, bat, BAT)
    if lives > 0:
        turn_x(rolled)
        place(SHAPE_BALL, ball_x, ball_y)
    for i in range(5):
        letter(points[i], 13 + i * 7, 8, 8)
    letter(max(lives, 0), 139, 8, 8)
    if lives <= 0:
        write(TEXT_TITLE, 8, 56, 16)
        write(TEXT_START, 34, 76, 8)


def main():
    while True:
        keys = receive()        # the screen sends the keys 30 times each second
        if lives > 0:
            move(keys)
        elif keys & KEY_GO:
            new_game()
        draw()
        finish()
