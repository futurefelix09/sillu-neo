"""Checks Pocket Python: the same program must do the same in normal Python and on the chip."""
import random
import unittest
from concurrent.futures import ThreadPoolExecutor

from hardware.pocket import in_python, translate
from hardware.soc_t2 import T2Board
from hardware.verilog import TOOLS

SHOW = '''
def show(n):
    """Send a number as eight letters."""
    for part in range(8):
        send(97 + (n >> 28 - 4 * part & 15))
'''


def python_says(text, **names):
    said = []
    space = in_python(text, {"send": said.append, "receive": lambda: 0, **names})
    space["main"]()
    return "".join(map(chr, said))


def chip_says(name, text, count, sent=(0,), room=1024):
    words, _ = translate(text, room=room)
    board = T2Board(name, words, [0], size=(16, 8), ticks_per_bit=8)
    return "".join(a for a, _ in board.talk(list(sent), len(sent), count)[0])


PROGRAM = '''
LIST = [5, -3, 100000, 7]
COUNT = 6
numbers = [0] * COUNT
total = 3


def add(a, b, c):
    global total
    total += a - b + c
    return total


def many(a, b, c):
    d = a + 1
    e = b + d
    f = c + e
    if a > 0:
        d += many(a - 1, e, f)      # it must not change our own d, e and f
    return a + b * 2 + c * 4 + d * 8 + e * 16 + f * 32


def deep(n):
    return 1 if n < 2 else n + deep(n - 1)


def main():
    global total
    receive()                   # by then somebody is listening
    for i in range(COUNT):
        numbers[i] = i * i - 7
    numbers[2] += 40
    for i in range(COUNT):
        show(numbers[i])
    for i in range(20, 0, -6):
        if i == 8:
            continue
        show(i)
    show(i)
    for i in range(3, 50, 7):
        if numbers[1] == i:
            break
    show(i)
    x = 0
    while True:
        x += 1
        if x > 4 and not x & 1 or x == 100:
            break
    show(x)
    show(add(1, 2, 3) + add(4, add(5, 6, 7), 8) * 2)
    show(total)
    show(deep(9))
    show(many(3, 1, 2))
    big = -100000
    for i in range(0, 20, 6):
        show(big >> i)
        show(3 << i)
    GRAPHICS[600] = 77              # far enough to need another base address
    GRAPHICS[5] = 78
    GRAPHICS[COUNT * 100 + 1] = 79
    i = 600
    show(GRAPHICS[i] * 1000 + GRAPHICS[i + 1] * 100 + GRAPHICS[5] + GRAPHICS[600])
    show(LIST_OF_BIG[1] + LIST_OF_BIG[0])
    show(min(x, 3) - max(-5, total) + abs(-x) + abs(7))
    show(-7 // 4 + (-7 % 4) * 1000)
    show(-x // 4 + (-x % 8) * 4096 + (total % 4096))
    show(-x >> 1)
    show(3 * x + x * 5 - x * -100000)
    show((x > 3) + (x < 3) * 16 + (1 < x <= 6) * 256)
    show(x << 3 | 5 ^ x & ~2)
    total = 0x7fffffff if total else 0
    show(total)
'''.replace("LIST =", "small =").replace("LIST_OF_BIG", "small")


def random_program(seed):
    """Long calculations with names, lists and functions, and small enough numbers."""
    rng = random.Random(seed)

    def number(depth):
        kind = rng.randrange(10 if depth else 3)
        if kind == 0:
            return str(rng.choice([0, 1, -1, 7, -9, 100, 2047, 2048, -2049, 70000]))
        if kind < 3:
            return rng.choice(["a", "b", "c", "g", "items[a & 7]", "items[3]", "items[(b & 3) + 2]"])
        one, two = number(depth - 1), number(depth - 1)
        if kind == 3:
            return f"(({one} & 1023) * ({two} % 512))"
        if kind == 4:
            return f"mix({one} >> 4, {two} >> 5)"
        if kind == 5:
            return f"({one} if {test(depth - 1)} else {two})"
        if kind == 6:
            return f"{rng.choice(['min', 'max'])}({one}, {two})"
        if kind == 7:
            return f"(({one}) >> {rng.randrange(1, 9)})"
        if kind == 8:
            return f"({one} {rng.choice('&|^')} {two})"
        return f"((({one}) >> 3) {rng.choice('+-')} (({two}) >> 3))"

    def test(depth):
        if depth and rng.randrange(3) == 0:
            return f"({test(depth - 1)} {rng.choice(['and', 'or'])} {test(depth - 1)})"
        if depth and rng.randrange(5) == 0:
            return f"not {test(depth - 1)}"
        return f"{number(0)} {rng.choice(['<', '>', '<=', '>=', '==', '!='])} {number(0)}"

    lines = []
    for _ in range(12):
        name = rng.choice(["a", "b", "c", "g", "items[b & 7]", "items[5]"])
        lines.append(rng.choice([f"{name} = {number(3)}", f"{name} = ({name} >> 1) - (({number(2)}) >> 1)",
                                 f"if {test(2)}:\n            {name} = {number(2)}"]))
        lines.append("a &= 0xFFFFF" if "a =" in lines[-1] else "pass")
    body = "\n        ".join(lines)
    return f'''
g = {rng.randrange(-999, 999)}
items = {[rng.randrange(-99999, 99999) for _ in range(8)]}
{SHOW}

def mix(x, y):
    return (x ^ y) - (g >> 2)


def main():
    global g
    receive()                   # by then somebody is listening
    a = 5
    b = -77
    c = 1234
    for turn in range(3):
        {body}
        show(a)
        show(b ^ c)
        show(g)
        show(items[turn] ^ items[turn + 4])
'''


@unittest.skipUnless(TOOLS.exists(), "needs OSS CAD Suite")
class PocketTests(unittest.TestCase):
    def test_every_part_of_the_language(self):
        expected = python_says(SHOW + PROGRAM, GRAPHICS=[0] * 1024)
        self.assertEqual(chip_says("test_pocket", SHOW + PROGRAM, len(expected)), expected)

    def test_the_calculated_stack_is_enough(self):
        """With exactly that much room, the stack must not reach the program's numbers."""
        text = SHOW + '''
last = 1234567


def three(a, b, c):
    d = a + b
    e = b + c
    return (d << 1) + (e ^ two(d, e) + (a - two(b, c)))


def two(a, b):
    c = a * b
    d = c + one(a) - (b + one(b))
    return d


def one(a):
    b = a + 1
    c = b + 1
    return a + b + c


def main():
    receive()                   # by then somebody is listening
    show(three(5, 6, 7) + (three(1, 2, 3) - three(3, 2, 1)))
    show(last)
'''
        _, facts = translate(text)
        room = facts.instructions + len(facts.values) + facts.deepest
        expected = python_says(text)
        self.assertEqual(chip_says("test_pocket_stack", text, 16, room=room), expected)
        with self.assertRaisesRegex(ValueError, "room"):
            translate(text, room=room - 1)

    def test_random_programs(self):
        programs = [random_program(seed) for seed in range(60)]
        expected = [python_says(p) for p in programs]
        with ThreadPoolExecutor(3) as pool:
            jobs = [pool.submit(chip_says, f"test_pocket_{i % 3}_{i}", p, len(e))
                    for i, (p, e) in enumerate(zip(programs, expected))]
            for i, (job, e) in enumerate(zip(jobs, expected)):
                self.assertEqual(job.result(), e, programs[i])

    def test_talking_and_outside_memory(self):
        text = '''
def main():
    for i in range(4):
        GRAPHICS[10 + i] = receive() + 1
        AI[i] = GRAPHICS[10 + i] << 8
    for i in range(4):
        send(GRAPHICS[i + 10])
        send(AI[3 - i] >> 8)
    send(68 + lost_byte())
'''
        self.assertEqual(chip_says("test_pocket_talk", text, 9, b"abcd"), "becddcebD")

    def test_big_multiplications(self):
        text = SHOW + '''
def main():
    receive()                   # by then somebody is listening
    a = 200000
    b = -10737
    show(a * b)
    show(b * a * -1)
    show(0x7fffffff * -1)
    a = 46340
    show(a * a)
    show(-1073741824 * (a >> 14))
'''
        expected = python_says(text)
        self.assertEqual(chip_says("test_pocket_times", text, len(expected)), expected)

    def test_items_next_to_each_other(self):
        """The place in an outside list is worked out once, until something changes it."""
        text = SHOW + '''
at = 3


def small(a, b, c, d, e, f):
    """Calls nobody, and has more names than fit without saving."""
    p = a + 40
    q = b
    GRAPHICS[p] = c
    GRAPHICS[p + 1] = d
    GRAPHICS[q] = e
    GRAPHICS[p + 2] = f
    AI[p] = 5
    GRAPHICS[p + 3] = GRAPHICS[q] + AI[p]
    return p


def other(p):
    GRAPHICS[p + 1] = 9
    return p + 1


def main():
    global at
    receive()                   # by then somebody is listening
    p = at
    GRAPHICS[p] = 10
    GRAPHICS[p + 1] = 11
    p += 4
    GRAPHICS[p] = 12
    if at == 3:
        p = 20
        GRAPHICS[p] = 13
    GRAPHICS[p + 1] = 14            # p came from one of two places
    p = 24
    if at == 4:                     # this does not happen
        p = 26
        GRAPHICS[p] = 15
    GRAPHICS[p + 1] = 18
    GRAPHICS[p] = 19
    other(64)
    GRAPHICS[p + 2] = 21
    for i in range(5):
        GRAPHICS[i + 30] = i * 3
        GRAPHICS[i + 31] = i
    GRAPHICS[p + 2] = other(60) + GRAPHICS[p]
    GRAPHICS[p + 3] = 16
    p = GRAPHICS[p + 3]
    GRAPHICS[p] = 17
    k = 0
    while k < 3:
        GRAPHICS[k + 70] = 5
        k += 1
        GRAPHICS[k + 80] = 6
    show(small(1, 2, 3, 4, 5, 6) + p)
    for i in range(90):
        show(GRAPHICS[i])
'''
        expected = python_says(text, GRAPHICS=[0] * 1024, AI=[0] * 256)
        self.assertEqual(chip_says("test_pocket_items", text, len(expected)), expected)

    def test_mistakes_are_explained(self):
        for text, why in (("def main():\n    x = 7 // 3 * y", "line 2"), ("def main():\n    x = y / 2", "line 2"),
                          ("x = 5", "main"), ("def main():\n    foo(3)", "foo is not known"),
                          ("def main():\n    for i in range(4):\n        i += 1", "line 3: i is counting"),
                          ("a = [0] * 4\ndef main():\n    a[4] = 1", "4 items"),
                          ("def main():\n    x = 3 or 4\n    y = x or 2", "comparisons")):
            with self.assertRaisesRegex(ValueError, why):
                translate(text)
        with self.assertRaisesRegex(ValueError, "room"):
            translate("a = [0] * 250\ndef main():\n    pass", room=256)
        with self.assertRaisesRegex(OverflowError, "32 bits"):
            python_says("def main():\n    x = 200000\n    send(x * x)")
        with self.assertRaisesRegex(OverflowError, "32 bits"):
            python_says("def main():\n    x = 0x7fffffff\n    send(x + 1)")
        with self.assertRaisesRegex(OverflowError, "32 bits"):
            python_says("def main():\n    x = 0x7fffffff\n    x += 1")


if __name__ == "__main__":
    unittest.main()
