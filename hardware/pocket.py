"""Pocket Python: turns a small part of Python into instructions for Sillu Neo's processor.

So a game can be written in simple Python, and the same file runs in normal Python (to
try it out) and on the chip.

What it knows:
  whole numbers of 32 bits, lists of numbers with a fixed size, functions
  + - * & | ^ << >> ~, comparisons, and / or / not, "a if b else c", min, max, abs
  // and % by 2, 4, 8, 16... (the processor cannot divide)
  if, while, for x in range(...), break, continue, return, global

NAMES in capitals are fixed numbers. The program starts at main().
Do not use a loop's counter after the loop if the loop may not have run at all.
"""
import ast

from .riscv import assemble_riscv

MOST_LOCALS = 12
TEMPORARY = ["t0", "t1", "t2", "t3", "t4", "t5", "t6", "a6"]
HELD = "a7"                     # remembers where we are in an outside list, see address()
LOCAL = [f"s{i}" for i in range(MOST_LOCALS)]
# A function that calls no other can use these for its names. Nobody else needs them then, so
# it does not have to save anything.
FREE = [f"a{i}" for i in range(6)]
# Lists that are really other parts of the chip.
OUTSIDE = {"RAM": 0x10000000, "AI": 0x20000000, "GRAPHICS": 0x50000000, "PIXELS": 0x70000000, "SOUND": 0x80000000,
           "COMMANDS": 0xB0000000, "WEIGHTS": 0xC0000000}
# Functions that are one read or write: (address, what the function does).
DEVICES = {"receive": (0x40000000, "read"), "send": (0x40000000, "write"),
           "lost_byte": (0x40000004, "read"),
           "start_ai": (0x30000000, "start"), "start_teams": (0x30000000, "write"), "wait_for_ai": (0x30000000, "read"),
           "start_drawing": (0x60000000, "write"), "wait_for_drawing": (0x60000000, "read"),
           "screen": (0x60000004, "read"), "time": (0xA0000000, "read"), "ram_part": (0xF0000000, "write")}
SIMPLE = {ast.Add: "add", ast.Sub: "sub", ast.BitAnd: "and", ast.BitOr: "or", ast.BitXor: "xor",
          ast.LShift: "sll", ast.RShift: "sra"}
COMPARE = {ast.Eq: ("beq", 0), ast.NotEq: ("bne", 0), ast.Lt: ("blt", 0), ast.GtE: ("bge", 0),
           ast.Gt: ("blt", 1), ast.LtE: ("bge", 1)}
OPPOSITE = {"beq": "bne", "bne": "beq", "blt": "bge", "bge": "blt"}


def power(n):
    """3 for 8, and so on. None if n is not such a number."""
    return n.bit_length() - 1 if n is not None and n > 0 and n & n - 1 == 0 else None


class Translator:
    def __init__(self, text, constants=None, lists=None, loader_at=None):
        self.lines, self.labels = [], 0
        self.fixed = dict(constants or {})
        self.values, self.places, self.functions = [], {}, {}
        self.held = None                # which (list, name) the register HELD stands for
        self.calls, self.frames = {}, {}  # who calls whom, and room on the stack
        for name, numbers in (lists or {}).items():
            self._list(name, numbers)
        bodies = []
        for node in ast.parse(text).body:
            if isinstance(node, ast.FunctionDef):
                if node.args.defaults or len(node.args.args) > 6:
                    self._fail(node, "functions take up to 6 plain arguments")
                self.functions[node.name] = len(node.args.args)
                bodies.append(node)
            elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                self._global(node.targets[0].id, node.value)
            elif not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)):
                self._fail(node, "outside of functions there can only be names = numbers")
        if self.functions.get("main") != 0:
            raise ValueError("the program needs a function main()")
        if loader_at is not None:
            self.lines.append("j THE_LOADER")
        self.loader_at = 4 * (loader_at or 0)
        self.emit("li sp, STACK_TOP", "li gp, DATA_MIDDLE", "jal ra, f_main", "the_end:", "j the_end")
        for body in bodies:
            self._function(body)

    def words(self, room):
        """The contents of the processor's memory: instructions, then the program's numbers.
        The rest is for the stack. room: size in words."""
        text = "\n".join(self.lines)
        count = len(assemble_riscv(text, {"STACK_TOP": 0, "DATA_MIDDLE": 0, "THE_LOADER": 0}))
        code = assemble_riscv(text, {"STACK_TOP": 4 * room, "DATA_MIDDLE": 4 * count + 2048,
                                      "THE_LOADER": self.loader_at})
        self.instructions, self.stack = count, room - count - len(self.values)
        self.deepest = self._deepest("main", ())
        if self.stack < self.deepest:
            raise ValueError(f"the program needs {count} + {len(self.values)} words, and room for "
                             f"{self.deepest} more, but there are {room}")
        return code + [v & 0xFFFFFFFF for v in self.values]

    def _deepest(self, name, before):
        """The most words that this function and everything it calls put on the stack.
        A function that calls itself is counted 16 times."""
        if before.count(name) == 16:
            return 0
        return self.frames[name] + max((live + self._deepest(other, (*before, name))
                                        for other, live in self.calls[name]), default=0)

    # ---- Small helpers ----

    @staticmethod
    def _fail(node, why):
        raise ValueError(f"line {node.lineno}: {why}")

    def emit(self, *lines):
        self.lines += lines
        # After a label we may have come from somewhere else, and a function has its own.
        if any(line.endswith(":") or line.startswith("jal ra") for line in lines):
            self.held = None

    def label(self):
        self.labels += 1
        return f"l{self.labels}"

    def _list(self, name, numbers):
        self.places[name] = len(self.values), len(numbers)
        self.values += numbers

    def _global(self, name, node):
        number = self.constant(node)
        if number is not None:
            if name.isupper():
                self.fixed[name] = number
            else:
                self.places[name] = len(self.values), 0  # 0: one number, not a list
                self.values.append(number)
            return
        try:
            numbers = [self.constant(n) for n in node.elts] if isinstance(node, ast.List) else \
                      [self.constant(node.left.elts[0])] * self.constant(node.right)
        except (AttributeError, TypeError):
            numbers = [None]
        if None in numbers:
            self._fail(node, f"{name} must be a fixed number or a list of fixed numbers")
        self._list(name, numbers)

    def constant(self, node):
        """The number, if it is already known now."""
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, bool)):
            return int(node.value)
        if isinstance(node, ast.Name):
            return self.fixed.get(node.id)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.Invert)):
            n = self.constant(node.operand)
            return None if n is None else -n if isinstance(node.op, ast.USub) else ~n
        if isinstance(node, ast.BinOp):
            a, b = self.constant(node.left), self.constant(node.right)
            if a is not None and b is not None:
                return {ast.Add: lambda: a + b, ast.Sub: lambda: a - b, ast.Mult: lambda: a * b,
                        ast.LShift: lambda: a << b, ast.RShift: lambda: a >> b, ast.BitOr: lambda: a | b,
                        ast.BitAnd: lambda: a & b, ast.BitXor: lambda: a ^ b,
                        ast.FloorDiv: lambda: a // b, ast.Mod: lambda: a % b}[type(node.op)]()
        return None

    def number(self, to, n):
        n = (n + (1 << 31) & 0xFFFFFFFF) - (1 << 31)
        self.emit(f"addi {to}, zero, {n}" if -2048 <= n < 2048 else f"li {to}, {n}")

    def offset(self, place):
        """Where a number of the program is, counted from gp."""
        n = 4 * place - 2048
        if not -2048 <= n < 2048:
            raise ValueError("the program has too many numbers and lists: 1024 is the most")
        return n

    # ---- Functions and statements ----

    def _function(self, node):
        calls = any(isinstance(part, ast.Call) and getattr(part.func, "id", None) in self.functions
                    for part in ast.walk(node))
        self.room = LOCAL if calls else (FREE + LOCAL)[:MOST_LOCALS]
        self.locals = {a.arg: self.room[i] for i, a in enumerate(node.args.args)}
        self.held = None
        self.globals, self.loops, self.name = set(), [], node.name
        self.calls[node.name] = set()
        for part in ast.walk(node):
            if isinstance(part, ast.Global):
                self.globals.update(part.names)
        for part in ast.walk(node):
            if isinstance(part, ast.Name) and isinstance(part.ctx, ast.Store) and part.id not in self.globals:
                self._local(part, part.id)
        start = len(self.lines)
        if calls:
            for i, a in enumerate(node.args.args):
                self.emit(f"addi {self.locals[a.arg]}, a{i}, 0")
        for statement in node.body:
            self.statement(statement)
        body, self.lines = self.lines[start:], self.lines[:start]
        saved = ["ra"] * calls + [r for r in self.locals.values() if r in LOCAL]
        self.frames[node.name] = len(saved)
        self.emit(f"f_{node.name}:")
        if saved:
            self.emit(f"addi sp, sp, {-4 * len(saved)}")
        self.emit(*(f"sw {r}, {4 * i}(sp)" for i, r in enumerate(saved)))
        self.emit(*body, f"end_{node.name}:")
        self.emit(*(f"lw {r}, {4 * i}(sp)" for i, r in enumerate(saved)))
        if saved:
            self.emit(f"addi sp, sp, {4 * len(saved)}")
        self.emit("jalr zero, 0(ra)")

    def _local(self, node, name):
        if name in self.fixed or name in OUTSIDE:
            self._fail(node, f"{name} cannot be changed")
        if name not in self.locals:
            if len(self.locals) == MOST_LOCALS:
                self._fail(node, f"a function can have at most {MOST_LOCALS} names of its own")
            self.locals[name] = self.room[len(self.locals)]
        return self.locals[name]

    def statement(self, node):
        if isinstance(node, (ast.Global, ast.Pass)):
            pass
        elif isinstance(node, ast.Expr):
            if not isinstance(node.value, ast.Constant):  # not just a remark
                self.value(node.value, 0)
        elif isinstance(node, ast.Assign) and len(node.targets) == 1:
            self.assign(node.targets[0], node.value)
        elif isinstance(node, ast.AugAssign):
            self.assign(node.target, ast.copy_location(
                ast.BinOp(self._reading(node.target), node.op, node.value), node))
        elif isinstance(node, ast.If):
            other, end = self.label(), self.label()
            self.jump(node.test, other, False)
            self.block(node.body)
            if node.orelse:
                self.emit(f"j {end}")
            self.emit(f"{other}:")
            self.block(node.orelse)
            self.emit(f"{end}:")
        elif isinstance(node, ast.While) and not node.orelse:
            again, end = self.label(), self.label()
            self.emit(f"{again}:")
            self.jump(node.test, end, False)
            self.loops.append((again, end))
            self.block(node.body)
            self.loops.pop()
            self.emit(f"j {again}", f"{end}:")
        elif isinstance(node, ast.For) and not node.orelse:
            self.count(node)
        elif isinstance(node, (ast.Break, ast.Continue)):
            self.emit(f"j {self.loops[-1][isinstance(node, ast.Break)]}")
        elif isinstance(node, ast.Return):
            if node.value:
                self.emit(f"addi a0, {self.value(node.value, 0)}, 0")
            self.emit(f"j end_{self.name}")
        else:
            self._fail(node, f"{type(node).__name__} is not known here")

    @staticmethod
    def _reading(node):
        if isinstance(node, ast.Name):
            return ast.copy_location(ast.Name(node.id, ast.Load()), node)
        return ast.copy_location(ast.Subscript(node.value, node.slice, ast.Load()), node)

    def block(self, statements):
        for statement in statements:
            self.statement(statement)

    def count(self, node):
        """for x in range(...)"""
        call = node.iter
        if not (isinstance(call, ast.Call) and getattr(call.func, "id", "") == "range"
                and isinstance(node.target, ast.Name) and node.target.id in self.locals):
            self._fail(node, "only: for name in range(...)")
        parts = call.args if len(call.args) > 1 else [ast.copy_location(ast.Constant(0), node), *call.args]
        step = self.constant(parts[2]) if len(parts) > 2 else 1
        if not step:
            self._fail(node, "the step must be a fixed number")
        for part in (n for statement in node.body for n in ast.walk(statement)):
            if isinstance(part, ast.Name) and isinstance(part.ctx, ast.Store) and part.id == node.target.id:
                self._fail(part, f"{part.id} is counting this loop, so it cannot be changed here")
        counter = self.locals[node.target.id]
        again, following, last, end = (self.label() for _ in range(4))
        first = self.value(parts[0], 0)
        limit = self.constant(parts[1])
        if limit is None:  # keep it, because Python looks at it only once
            hidden = self._local(node, f"limit {node.lineno}")
            self.emit(f"addi {hidden}, {self.value(parts[1], first == TEMPORARY[0])}, 0")
        self.emit(f"addi {counter}, {first}, 0", f"{again}:")
        if limit is not None:
            hidden = TEMPORARY[0]
            self.number(hidden, limit)
        self.emit(f"bge {counter}, {hidden}, {last}" if step > 0 else f"bge {hidden}, {counter}, {last}")
        self.loops.append((following, end))
        self.block(node.body)
        self.loops.pop()
        self.emit(f"{following}:", f"addi {counter}, {counter}, {step}", f"j {again}",
                  f"{last}:", f"addi {counter}, {counter}, {-step}", f"{end}:")  # as in Python

    def assign(self, target, value):
        if isinstance(target, ast.Name):
            if target.id in self.globals:
                if self.places.get(target.id, (0, 1))[1]:
                    self._fail(target, f"{target.id} is not a number of the whole program")
                self.emit(f"sw {self.value(value, 0)}, {self.offset(self.places[target.id][0])}(gp)")
            else:
                to = self.locals[target.id]
                found = self.value(value, 0, to)
                if found != to:
                    self.emit(f"addi {to}, {found}, 0")
                if self.held and self.held[1] == target.id:
                    self.held = None
        elif isinstance(target, ast.Subscript):
            found = self.value(value, 0)
            base, offset = self.address(target, found == TEMPORARY[0])
            self.emit(f"sw {found}, {offset}({base})")
        else:
            self._fail(target, "only names and items of lists can be changed")

    # ---- Numbers ----

    def register(self, depth):
        if depth >= len(TEMPORARY):
            raise ValueError("a line is too complicated, split it")
        return TEMPORARY[depth]

    def address(self, node, depth):
        """Where an item of a list is, as (register, offset)."""
        name = getattr(node.value, "id", None)
        index, extra = node.slice, 0
        if isinstance(index, ast.BinOp) and isinstance(index.op, ast.Add):
            extra = self.constant(index.right)
            index, extra = (index.left, extra) if extra is not None else (node.slice, 0)
        fixed, to = self.constant(node.slice), self.register(depth)
        if name in OUTSIDE:
            start = OUTSIDE[name]
            if fixed is not None:
                full = start + 4 * fixed
                self.number(to, full + 2048 >> 12 << 12)
                return to, (full + 2048 & 0xFFF) - 2048
            if isinstance(index, ast.Name) and index.id in self.locals:
                # Often many items follow, such as GRAPHICS[p + 1] and GRAPHICS[p + 2]. So work
                # out where GRAPHICS[p] is only once, until p changes.
                if self.held != (name, index.id):
                    self.number("tp", start)
                    self.emit(f"slli {HELD}, {self.locals[index.id]}, 2", f"add {HELD}, {HELD}, tp")
                    self.held = name, index.id
                return self._near(HELD, 4 * extra)
            other = "tp"
            self.emit(f"slli {to}, {self.value(index, depth)}, 2")
            self.number(other, start)
            self.emit(f"add {to}, {to}, {other}")
            return self._near(to, 4 * extra)
        if name not in self.places or not self.places[name][1]:
            self._fail(node, f"{name} is not a list")
        first, size = self.places[name]
        if fixed is not None:
            if not 0 <= fixed < size:
                self._fail(node, f"{name} has {size} items")
            return "gp", self.offset(first + fixed)
        self.emit(f"slli {to}, {self.value(index, depth)}, 2", f"add {to}, {to}, gp")
        return self._near(to, 4 * extra + 4 * first - 2048)

    def _near(self, register, offset):
        if not -2048 <= offset < 2048:
            raise ValueError("an item of a list is too far away")
        return register, offset

    def value(self, node, depth, to=None):
        """Work out a number. Returns the register it is in: "to" (if possible), a name's
        own register, or the temporary register at this depth."""
        fixed = self.constant(node)
        to = to or self.register(depth)
        if fixed is not None:
            if fixed == 0:
                return "zero"
            self.number(to, fixed)
            return to
        if isinstance(node, ast.Name):
            if node.id in self.locals:
                return self.locals[node.id]
            if self.places.get(node.id, (0, 1))[1]:
                self._fail(node, f"{node.id} is not a number")
            self.emit(f"lw {to}, {self.offset(self.places[node.id][0])}(gp)")
        elif isinstance(node, ast.Subscript):
            base, offset = self.address(node, depth)
            self.emit(f"lw {to}, {offset}({base})")
        elif isinstance(node, ast.BinOp):
            self.calculate(node, depth, to)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            self.emit(f"sub {to}, zero, {self.value(node.operand, depth)}")
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Invert):
            self.emit(f"xori {to}, {self.value(node.operand, depth)}, -1")
        elif isinstance(node, ast.Call):
            self.call(node, depth, to)
        elif isinstance(node, ast.IfExp):
            other, end, here = self.label(), self.label(), self.register(depth)
            self.jump(node.test, other, False, depth)
            self.emit(f"addi {here}, {self.value(node.body, depth)}, 0", f"j {end}", f"{other}:")
            self.emit(f"addi {here}, {self.value(node.orelse, depth)}, 0", f"{end}:")
            return here
        elif isinstance(node, (ast.Compare, ast.BoolOp, ast.UnaryOp)):
            if isinstance(node, ast.BoolOp) and not all(
                    isinstance(v, (ast.Compare, ast.BoolOp, ast.UnaryOp)) for v in node.values):
                self._fail(node, "as a number, and / or can only join comparisons")
            end, here = self.label(), self.register(depth)  # 1 if it is true, otherwise 0
            no = self.label()
            self.jump(node, no, False, depth)
            self.emit(f"addi {here}, zero, 1", f"j {end}", f"{no}:", f"addi {here}, zero, 0", f"{end}:")
            return here
        else:
            self._fail(node, f"{type(node).__name__} is not known here")
        return to

    def calculate(self, node, depth, to):
        kind, right = type(node.op), self.constant(node.right)
        left = node.left
        if self.constant(left) is not None and kind in (ast.Mult, ast.Add, ast.BitAnd, ast.BitOr, ast.BitXor):
            left, right = node.right, self.constant(node.left)  # put the fixed number on the right
            other = node.left
        else:
            other = node.right
        shift = power(right) if kind in (ast.Mult, ast.FloorDiv, ast.Mod) else None
        if kind in (ast.FloorDiv, ast.Mod) and shift is None:
            self._fail(node, "can only divide by 2, 4, 8, 16 and so on")
        one = self.value(left, depth)
        if kind is ast.Mult and shift is not None:
            self.emit(f"slli {to}, {one}, {shift}")
        elif kind is ast.FloorDiv:
            self.emit(f"srai {to}, {one}, {shift}")
        elif kind is ast.Mod and right <= 2048:
            self.emit(f"andi {to}, {one}, {right - 1}")
        elif kind in (ast.LShift, ast.RShift) and right is not None:
            self.emit(f"{'slli' if kind is ast.LShift else 'srai'} {to}, {one}, {right}")
        elif right is not None and kind in (ast.Add, ast.Sub, ast.BitAnd, ast.BitOr, ast.BitXor) \
                and -2048 <= (right := -right if kind is ast.Sub else right) < 2048:
            name = {ast.BitAnd: "andi", ast.BitOr: "ori", ast.BitXor: "xori"}.get(kind, "addi")
            self.emit(f"{name} {to}, {one}, {right}")
        else:
            deeper = depth + (one == TEMPORARY[depth])
            if kind is ast.Mod:
                two = self.register(deeper)
                self.number(two, self.constant(node.right) - 1)
                self.emit(f"and {to}, {one}, {two}")
                return
            two = self.value(other, deeper)
            if kind is ast.Mult:
                self.emit(f"mul {to}, {one}, {two}")
            elif kind in SIMPLE:
                self.emit(f"{SIMPLE[kind]} {to}, {one}, {two}")
            else:
                self._fail(node, f"{kind.__name__} is not known here")

    def call(self, node, depth, to):
        name = getattr(node.func, "id", None)
        if name in ("min", "max") and len(node.args) == 2:
            here, end = self.register(depth), self.label()
            one = self.value(node.args[0], depth)
            if one != here:
                self.emit(f"addi {here}, {one}, 0")
            two = self.value(node.args[1], depth + 1)
            self.emit(f"bge {here}, {two}, {end}" if name == "max" else f"bge {two}, {here}, {end}",
                      f"addi {here}, {two}, 0", f"{end}:", f"addi {to}, {here}, 0")
        elif name == "abs" and len(node.args) == 1:
            here, end = self.register(depth), self.label()
            one = self.value(node.args[0], depth)
            self.emit(f"addi {here}, {one}, 0", f"bge {here}, zero, {end}", f"sub {here}, zero, {here}",
                      f"{end}:", f"addi {to}, {here}, 0")
        elif name in DEVICES:
            address, job = DEVICES[name]
            if len(node.args) != (job == "write"):
                self._fail(node, f"{name} takes {int(job == 'write')} numbers")
            found = self.value(node.args[0], depth) if job == "write" else "zero"
            self.number("tp", address & ~0xFFF)
            offset = address & 0xFFF
            self.emit(f"lw {to}, {offset}(tp)" if job == "read" else f"sw {found}, {offset}(tp)")
        elif name in self.functions:
            if len(node.args) != self.functions[name] or node.keywords:
                self._fail(node, f"{name} takes {self.functions[name]} numbers")
            live = TEMPORARY[:depth]
            self.calls[self.name].add((name, depth))
            if live:
                self.emit(f"addi sp, sp, {-4 * depth}",
                          *(f"sw {r}, {4 * i}(sp)" for i, r in enumerate(live)))
            found, used = [], 0
            for argument in node.args:
                found.append(self.value(argument, used))
                used += found[-1] == TEMPORARY[used]
            self.emit(*(f"addi a{i}, {r}, 0" for i, r in enumerate(found)), f"jal ra, f_{name}")
            if live:
                self.emit(*(f"lw {r}, {4 * i}(sp)" for i, r in enumerate(live)),
                          f"addi sp, sp, {4 * depth}")
            self.emit(f"addi {to}, a0, 0")
        else:
            self._fail(node, f"the function {name} is not known here")

    def jump(self, node, target, wanted, depth=0):
        """Go to target if the condition is as wanted, otherwise carry on."""
        fixed = self.constant(node)
        if fixed is not None:
            if bool(fixed) == wanted:
                self.emit(f"j {target}")
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            self.jump(node.operand, target, not wanted, depth)
        elif isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And) != wanted:  # any part can decide it
                for part in node.values:
                    self.jump(part, target, wanted, depth)
            else:
                end = self.label()
                for part in node.values[:-1]:
                    self.jump(part, end, not wanted, depth)
                self.jump(node.values[-1], target, wanted, depth)
                self.emit(f"{end}:")
        elif isinstance(node, ast.Compare):
            if len(node.ops) > 1:  # a <= b < c
                pieces = [node.left, *node.comparators]
                parts = [ast.copy_location(ast.Compare(a, [op], [b]), node)
                         for a, op, b in zip(pieces, node.ops, pieces[1:])]
                return self.jump(ast.copy_location(ast.BoolOp(ast.And(), parts), node), target, wanted, depth)
            if type(node.ops[0]) not in COMPARE:
                self._fail(node, "this comparison is not known here")
            name, swap = COMPARE[type(node.ops[0])]
            one = self.value(node.left, depth)
            two = self.value(node.comparators[0], depth + (one == TEMPORARY[depth]))
            if swap:
                one, two = two, one
            self.emit(f"{name if wanted else OPPOSITE[name]} {one}, {two}, {target}")
        else:
            self.emit(f"{'bne' if wanted else 'beq'} {self.value(node, depth)}, zero, {target}")


def translate(text, constants=None, lists=None, room=2048, loader_at=None):
    """Returns (the words for the processor's memory, the translator with some facts).
    loader_at: the word where loader.py is. Then word 0 goes there, and the program begins at 1."""
    translator = Translator(text, constants, lists, loader_at)
    return translator.words(room), translator


class _Careful(ast.NodeTransformer):
    """Lets normal Python complain where the chip would get a different answer."""

    def visit_AugAssign(self, node):  # x += 1 becomes x = x + 1, as the translator does it
        sum_ = ast.copy_location(ast.BinOp(Translator._reading(node.target), node.op, node.value), node)
        return self.visit(ast.copy_location(ast.Assign([node.target], sum_), node))

    def visit_BinOp(self, node):
        self.generic_visit(node)
        name = {ast.Mult: "_times", ast.Add: "_plus", ast.Sub: "_minus", ast.LShift: "_left"}.get(type(node.op))
        if name is None:
            return node
        return ast.copy_location(ast.Call(ast.Name(name, ast.Load()), [node.left, node.right], []), node)


def _checked(calculate):
    top = 1 << 31

    def run(a, b):
        result = calculate(a, b)
        if not -top <= result < top:
            raise OverflowError(f"{result} does not fit in 32 bits")
        return result
    return run


def in_python(text, names):
    """Get a program ready to run in normal Python. names: everything it can use, such as
    GRAPHICS and receive. Returns its names; call ["main"]() to start it."""
    space = dict(names)
    # Fixed numbers are calculated by the translator too, so they need no checks.
    space |= {"_times": lambda a, b: a * b, "_plus": lambda a, b: a + b, "_minus": lambda a, b: a - b,
              "_left": lambda a, b: a << b}
    exec(compile(ast.fix_missing_locations(_Careful().visit(ast.parse(text))), "game", "exec"), space)
    space |= {"_times": _checked(lambda a, b: a * b), "_plus": _checked(lambda a, b: a + b),
              "_minus": _checked(lambda a, b: a - b), "_left": _checked(lambda a, b: a << b)}
    return space
