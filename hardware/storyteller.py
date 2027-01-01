"""The program that lets Sillu Neo write stories, up to four at the same time. It runs on the chip's
own processor.

The chip says "?" when it is ready. Then the computer only sends a few numbers: how many stories,
how many words each may have, and for each story 4 bytes that decide the luck, how many words the
opening has, and these words as numbers of 2 bytes. For each new word the chip answers with
4 x how many letters + which story, and the letters. No letters mean that this story is over. 255 means
that there was a problem.

The AI engine does the thinking: each of its teams reads one story. This program gives them one word
after the other, picks one of the best 8 next words, and looks up its letters in the big RAM. If the
dictionary is in groups (chip/groups.py), the engine first runs until it knows how good the best word of
each group may be. This program chooses the groups, and then the engine scores only their words. Names in
capitals are filled in by hardware/story_t2.py.
"""
luck = [1] * 4
count = [0] * 4                             # words in each opening
writing = [0] * 4                           # is this story still going on?
now = [0] * 4                               # the word that each team reads next
lowest = [0] * 4                            # for each story: a group with fewer points is not promising
top = [0] * 4
looked = [0] * 96                           # the groups that were scored for this word


def clear_story():
    """The first row of each group of keys or values must be 0 (see chip/helper.py)."""
    at = STORY_AT
    for head in range(HEADS):
        row = at
        for i in range(16):
            for j in range(row, row + 16):
                WEIGHTS[j] = 0
            row += KEY_ROWS
        for i in range(VALUE_GROUPS):
            for j in range(row, row + 16):
                WEIGHTS[j] = 0
            row += VALUE_ROWS
        at = row


def give(word, position, team):
    """A team gets its next word, and the angles that say where in the story it is."""
    place = NUMBERS + word * WORD_SIZE
    for i in range(team + X, team + X + 2 * WORD_SIZE, 8):
        pair = RAM[place]                   # two numbers of 16 bits
        AI[i] = pair << 16 >> 16
        AI[i + 1] = pair >> 16
        pair = RAM[place + 1]
        AI[i + 2] = pair << 16 >> 16
        AI[i + 3] = pair >> 16
        pair = RAM[place + 2]
        AI[i + 4] = pair << 16 >> 16
        AI[i + 5] = pair >> 16
        pair = RAM[place + 3]
        AI[i + 6] = pair << 16 >> 16
        AI[i + 7] = pair >> 16
        place += 4
    place = ANGLES + position * TURNS
    for i in range(team + TURN_AT, team + TURN_AT + TURNS):
        AI[i] = RAM[place]
        place += 1


def pick(story, best):
    """Usually a likely word, and sometimes a surprising one. Never one of the last 10%."""
    first = AI[best]
    total = 0
    for i in range(8):
        fall = min(first - AI[best + i] >> CLOSER, 0xFFFF) * FALL >> 10
        if fall < 1024:
            total += RAM[HALVES + (fall & 63)] >> (fall >> 6)
        chances[i] = total
    x = luck[story]                         # a simple machine for random numbers (xorshift)
    x ^= x << 13
    x ^= (x >> 17) & 0x7FFF
    x ^= x << 5
    luck[story] = x
    most = total * 9
    i = 0
    while chances[i] * 10 < most:           # the likely ones, together 90%
        i += 1
    goal = ((x >> 9) & 0x3FFF) * chances[i] >> 14
    i = 0
    while chances[i] <= goal:
        i += 1
    place = AI[best + 8 + i]
    if GROUPS:
        place = (looked[place >> 6] << 6) + (place & 63)
    return RAM[KNOWN + place]


def best_group(story):
    """The points of the best group, without those that are always scored."""
    at = story * TEAM_SIZE + TOTALS
    best = AI[at + ALWAYS]
    for i in range(at + ALWAYS + 1, at + GROUPS):
        if AI[i] > best:
            best = AI[i]
    return best


def choose_groups(stories):
    """The same as promising() in chip/groups.py. Returns how many, and "looked" says which."""
    margin = MARGIN
    chosen = MOST_GROUPS + 1
    while chosen > MOST_GROUPS:             # too many: be stricter
        for story in range(stories):
            lowest[story] = top[story] - margin
        margin -= (margin >> 2) + 1
        for i in range(ALWAYS):
            looked[i] = i
        chosen = ALWAYS
        for i in range(ALWAYS, GROUPS):
            at = TOTALS + i
            story = 0
            while story < stories:
                if picking[story] and AI[at] >= lowest[story]:
                    if chosen < MOST_GROUPS:
                        looked[chosen] = i
                    chosen += 1
                    story = stories
                at += TEAM_SIZE
                story += 1
    return chosen


def score_groups(stories):
    """Change the program of the AI engine, and let it score the words of the promising groups."""
    for story in range(stories):
        if picking[story]:
            top[story] = best_group(story)
    many = choose_groups(stories)
    at = GROUPS_AT + 3 * (MOST_GROUPS - many)
    COMMANDS[3] = SET_RUN + 2
    COMMANDS[4] = JUMP + at
    for i in range(many):
        COMMANDS[at] = SET_GROUP + looked[i] * GROUP_PIECES
        at += 3
    COMMANDS[BEST_AT] = FIND_BEST + (many << 4)
    start_teams(stories - 1)
    problem = wait_for_ai() & 2
    COMMANDS[3] = SET_RUN + 1
    return problem


picking = [0] * 4                           # does this story need a new word?
chances = [0] * 8


def say(word, story):
    start = RAM[PIECES + word]
    end = RAM[PIECES + word + 1]
    if end > start:
        send((end - start << 2) + story)
    for i in range(start, end):
        send(RAM[LETTERS + (i >> 2)] >> ((i & 3) << 3) & 255)


def listen(story):
    """The computer says how this story begins."""
    seed = receive()
    seed |= receive() << 8
    seed |= receive() << 16
    luck[story] = seed | receive() << 24
    count[story] = receive()
    start = OPENINGS + (story << 8)
    for i in range(start, start + count[story]):
        low = receive()
        RAM[i] = low | receive() << 8
    now[story] = RAM[start]
    writing[story] = 1


def go_on(story, position):
    """What this team reads next. Afterwards writing says whether the story goes on."""
    if position < count[story]:
        now[story] = RAM[OPENINGS + (story << 8) + position]
        return
    now[story] = pick(story, story * TEAM_SIZE + BEST)
    if now[story] <= LAST_MARK:             # the model says that the story is over
        writing[story] = 0
    else:
        say(now[story], story)


def main():
    clear_story()
    while True:
        send(63)                            # "?": ready
        stories = receive()
        most = receive()
        for story in range(stories):
            listen(story)
        left = stories
        problem = lost_byte()
        position = 0
        while left and problem == 0:
            for story in range(stories):
                if writing[story]:
                    give(now[story], position, story * TEAM_SIZE)
            COMMANDS[0] = SET_POSITION + position
            start_teams(stories - 1)
            position += 1
            problem = wait_for_ai() & 2
            if GROUPS and problem == 0:
                wanted = 0
                for story in range(stories):
                    picking[story] = 0
                    if writing[story] and position >= count[story]:
                        picking[story] = 1
                        wanted = 1
                if wanted:
                    problem = score_groups(stories)
            for story in range(stories):
                if writing[story] and problem == 0:
                    go_on(story, position)
                    if position == most:
                        writing[story] = 0
                    if writing[story] == 0:
                        send(story)
                        left -= 1
        if problem:
            send(255)
