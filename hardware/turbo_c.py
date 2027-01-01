"""An even faster Turbo (see hardware/turbo.py), for computers with a C compiler.

A chip has many parts that are the same. Sillu Neo has 32 painters, and all of them do the same
with other numbers. Processors of today have instructions that work on 8 or 16 numbers at once.
So this file looks for cells, registers and memories that can work side by side as a team, and
writes one line of C for the whole team. The compiler clang turns that into such instructions.

How to find a team: begin with parts of the chip that look the same, also when you look at what is
around them. The cells before and after them are teams too, if they are the same, and so on.
Mistakes here only cost time and never change a result: all in a team have the same kind and the
same sizes, and every input of every member is still taken from its own place.

The compiler is llvm-mingw, unpacked in tools/llvm-mingw. Without it, turbo.py uses the C#
compiler that is part of Windows, which is slower and gives the same results.
"""

import collections
import re
import subprocess

from hardware.turbo import OUTPUTS, Design, holder, mask
from hardware.verilog import PROJECT

COMPILER = PROJECT / "tools" / "llvm-mingw" / "bin" / "clang.exe"
SIZES = (16, 8)         # members of a team. Bigger ones are cut.
BLOCK = 16              # cells or teams in one block, at most
REGISTERS = 8           # registers or teams of registers in one block
HEAD = """// Made by hardware/turbo_c.py
typedef unsigned long long ulong;typedef long long i64;typedef unsigned uint;typedef unsigned short ushort;
typedef unsigned char byte;typedef signed char i8;typedef short i16;typedef int i32;
#define Odd(x) ((ulong)__builtin_parityll(x))
#define Least(a,b) ((a)<(b)?(a):(b))
#define Any(x) (__builtin_reduce_or(x)!=0)
#define OUT __declspec(dllexport)
"""
UNSIGNED = {8: "byte", 16: "ushort", 32: "uint", 64: "ulong"}


def space(width):
    """Bits that a number of a team gets."""
    return 16 if width <= 16 else 32 if width <= 32 else 64


class Teams(Design):
    """Turns one netlist into C, and a little C# around it."""

    # ---- Finding teams ----

    def _find_teams(self):
        """Fill cell_team, register_team and memory_team: name -> the names of the whole team."""
        cells, registers, memories = self.cells, self.registers, self.memories
        first_register, first_memory = len(cells), len(cells) + len(registers)
        count = first_memory + len(memories)
        maker = {out: i for i, (*_, out) in enumerate(cells)}
        maker.update({place: first_register + i for i, (place, _) in enumerate(registers)})

        def looks(i):
            """The inputs of thing i: [(name, pieces)]"""
            if i < first_register:
                c = cells[i][2]
                inputs = [(name, c[name]) for name in sorted(c) if name not in OUTPUTS]
            elif i < first_memory:
                inputs = [("D", registers[i - first_register][1])]
            else:
                inputs = [(f"{w} {k}", bits) for w, write in enumerate(memories[i - first_memory]["writes"])
                          for k, bits in enumerate(write)]
            if i < first_register and cells[i][0] == "$add":    # see _stretched
                return [(name, [(form[0], "stretched", len(bits), 0)] if (form := self._stretched(bits)) else self.pieces(bits))
                        for name, bits in inputs]
            return [(name, self.pieces(bits)) for name, bits in inputs]
        inputs = [looks(i) for i in range(count)]
        numbers = {}

        def kind(i):
            """Only things with the same number here can be in one team."""
            shape = tuple((name, tuple((place is None, 0 if place is None else at, width, shift)
                                       for place, at, width, shift in pieces)) for name, pieces in inputs[i])
            if i < first_register:
                name, p, _, out = cells[i]
                memory = memories[p["memory"]] if name == "read" else None
                key = (name, tuple(sorted((k, str(v)) for k, v in p.items() if k != "memory")), self.words[out],
                       memory and (memory["size"], memory["width"], memory["span"]), shape)
            elif i < first_memory:
                key = ("register", self.words[registers[i - first_register][0]], shape)
            else:
                memory = memories[i - first_memory]
                key = ("memory", memory["size"], memory["width"], memory["span"], shape)
            return numbers.setdefault(key, len(numbers))
        kinds = [kind(i) for i in range(count)]
        users = [[] for _ in range(count)]
        for i in range(count):
            for name, pieces in inputs[i]:
                for k, (place, *_) in enumerate(pieces):
                    if place in maker:
                        users[maker[place]].append((i, name, k))
            if i < first_register and cells[i][0] == "read":
                users[first_memory + cells[i][1]["memory"]].append((i, "memory", 0))
        around = kinds[:]           # changes with everything that is up to 4 steps away
        for _ in range(4):
            before = [hash((around[i], *(around[maker[place]] if place in maker else -1
                                         for _, pieces in inputs[i] for place, *_ in pieces))) for i in range(count)]
            around = [hash((before[i], *(sorted((kinds[u], k) for u, _, k in users[i]) if len(users[i]) < 9 else ())))
                      for i in range(count)]
        teams, team_of = [], {}

        def add(members):
            """Make a team. If they do not fit together, then maybe some of them do: often only
            the first one is different, because Yosys left out what is always 0 there."""
            if (len(set(members)) == len(members) and len({kinds[i] for i in members}) == 1
                    and not any(i in team_of for i in members)):
                for i in members:
                    team_of[i] = len(teams)
                teams.append(members)
                new.append(members)

        def split(things, key):
            result = collections.defaultdict(list)
            for one in things:
                result[key(one)].append(one)
            return result
        # The members stand in the order of the chip: bank 0, 1, 2, ... and not 0, 1, 10, 11, ...
        def number(i):
            name = (self.made_by[cells[i][3]] if i < first_register else memories[i - first_memory]["name"]
                    if i >= first_memory else self.made_by[registers[i - first_register][0]])
            return [int(part) for part in re.findall(r"\d+", name)], i
        alike = split(sorted(range(count), key=number), lambda i: (i >= first_memory, around[i])).values()
        new = []
        for begin in sorted(alike, key=lambda some: (some[0] < first_memory, -len(some), some[0])):
            begin = [i for i in begin if i not in team_of]
            if min(SIZES) <= len(begin) <= 64:
                add(begin)
            while new:
                members = new.pop()
                for name, (_, pieces) in enumerate(inputs[members[0]]):
                    for k in range(len(pieces)):
                        places = [inputs[i][name][1][k][0] for i in members]
                        if all(place in maker for place in places):
                            add([maker[place] for place in places])
                if members[0] < first_register and cells[members[0]][0] == "read":
                    add([first_memory + cells[i][1]["memory"] for i in members])
                using = [split(users[i], lambda one: (kinds[one[0]], *one[1:])) for i in members]
                for key in using[0]:
                    some = [[u for u, *_ in one.get(key, [])] for one in using]
                    if all(len(one) == 1 for one in some):
                        add([one[0] for one in some])
                    elif max(map(len, some)) < 9:       # tell them apart by what is around them
                        deeper = [split(one, around.__getitem__) for one in some]
                        for key_2 in deeper[0]:
                            same = [one.get(key_2, []) for one in deeper]
                            if all(len(one) == 1 for one in same):
                                add([one[0] for one in same])
        teams = [team for team in teams if team[0] >= first_register or not self._waits_for_itself(team, inputs, maker)]
        while circle := self._circle([team for team in teams if team[0] < first_register], inputs, maker, first_register):
            teams.remove(circle)
        for team in teams:
            for size in SIZES:
                while len(team) >= size:
                    part, team = team[:size], team[size:]
                    if part[0] < first_register:
                        names, where = [cells[i][3] for i in part], self.cell_team
                    elif part[0] < first_memory:
                        names, where = [registers[i - first_register][0] for i in part], self.register_team
                    else:
                        names, where = [i - first_memory for i in part], self.memory_team
                    where.update({name: tuple(names) for name in names})
        self.place_team = self.cell_team | self.register_team
        self.parts, self.part = {}, 0

    @staticmethod
    def _waits_for_itself(team, inputs, maker):
        """Does a member directly need another one?"""
        members = set(team)
        return any(maker.get(place) in members for i in team for _, pieces in inputs[i] for place, *_ in pieces)

    @staticmethod
    def _circle(teams, inputs, maker, cells):
        """A team that is part of a circle: it waits for others that wait for it. None if all is well."""
        unit = list(range(cells))
        for team in teams:
            for i in team:
                unit[i] = team[0]
        needs = collections.defaultdict(set)
        for i in range(cells):
            needs[unit[i]] |= {unit[maker[place]] for _, pieces in inputs[i] for place, *_ in pieces
                               if maker.get(place, cells) < cells}
        after = collections.defaultdict(list)
        for i, others in needs.items():
            for other in others:
                after[other].append(i)
        waits = {i: len(others) for i, others in needs.items()}
        ready = [i for i, n in waits.items() if not n]
        while ready:
            for i in after[ready.pop()]:
                waits[i] -= 1
                if not waits[i]:
                    ready.append(i)
        return next((team for team in teams if waits[team[0]]), None)

    def unit_work(self, size):
        return 1 if size == 1 else 1 + size / 8

    # ---- Where numbers are ----

    def look(self, place):
        at, bits, member = self.parts[self.part][place]
        return f"s[{at}]" if bits is None else f"((ulong)(({UNSIGNED[bits]}*)(s+{at}))[{member}])"

    def _stretched(self, bits):
        """Is this one number, maybe moved to the left, and with its highest bit repeated to
        fill the rest? Returns (place, width, how far to the left, is it repeated?) or None.
        The painters add up numbers that differ only in this, so then they can be a team."""
        pieces = self.pieces(bits)
        left = next((k for k, (place, one, *_) in enumerate(pieces) if place is not None or one), len(pieces))
        if left == len(pieces) or len(bits) <= 16:
            return None
        place, at, width, shift = pieces[left]
        if place is None or at or any(p[:3] != [place, width - 1, 1] for p in pieces[left + 1:]):
            return None
        return place, width, shift, len(pieces) > left + 1

    def _stretch(self, forms, bits, local):
        """C for a team of such numbers. There may be too many bits: the addition cuts them off."""
        size, places = len(forms), [place for place, *_ in forms]
        text, has = self._numbers(places, local)
        text = self._change(text, has, bits, size)

        def each(numbers):
            return f"(V{size}_{bits}){{{','.join(f'{n}ULL' for n in numbers)}}}"
        if any(width < self.words[place] for place, width, *_ in forms):
            text = f"({text}&{each([(1 << min(width, bits)) - 1 for _, width, *_ in forms])})"
        if any(repeated for *_, repeated in forms):
            top = each([1 << width - 1 if repeated and width <= bits else 0 for _, width, _, repeated in forms])
            text = f"(({text}^{top})-{top})"
        return f"({text}<<{each([shift for _, _, shift, _ in forms])})" if any(shift for _, _, shift, _ in forms) else text

    def peek(self, memory, at):
        team = self.memory_team.get(memory)      # the memories of a team are mixed: all first numbers, ...
        return f"m{memory}[({at})*{len(team)}]" if team else f"m{memory}[{at}]"

    def _give_places(self, me, used):
        """Give numbers their places in the memory of thread me. What is used together lies together."""
        self.part, where, at = me, {}, 0
        for place in used:
            if place in where:
                continue
            team = self.place_team.get(place)
            if team:
                bits = space(self.words[place])
                at = -(-at // 8) * 8
                where.update({p: (at, bits, k) for k, p in enumerate(team)})
                at += len(team) * bits // 64
            else:
                where[place] = at, None, 0
                at += 1
        self.parts[me] = where
        return at

    # ---- Writing C for a team ----

    @staticmethod
    def _change(text, old, new, size):
        return text if old == new else f"__builtin_convertvector({text},V{size}_{new})"

    def _numbers(self, places, local):
        """C for one number from each of these places, and how many bits each one gets."""
        size, team = len(places), self.place_team.get(places[0])
        if team == tuple(places):
            bits = space(self.words[places[0]])
            if team[0] in local:
                return f"t{team[0]}", bits
            return f"(*(V{size}_{bits}*)(s+{self.parts[self.part][places[0]][0]}))", bits
        bits, texts = space(max(self.words[p] for p in places)), []
        for p in places:
            team = self.place_team.get(p)
            near = team and team[0] in local
            texts.append(f"({UNSIGNED[bits]})" + (f"t{team[0]}[{team.index(p)}]" if near else self.look(p)))
        return f"((V{size}_{bits}){{{','.join(texts)}}})", bits

    def _other_bits(self, places, ats, wide, bits, local):
        """C for "wide" bits of the number in each place, from bit ats[k] on."""
        size, same = len(places), len(set(places)) == 1
        if same and wide == 1 and max(ats) - min(ats) < 16:
            low = min(ats)                      # look at one bit each
            text = (f"((({self._all(size, 16, f'({self.look(places[0])}>>{low})')}&(V{size}_16){{"
                    + ",".join(str(1 << at - low) for at in ats) + "})!=(ushort)0)&(ushort)1)")
            return self._change(f"((V{size}_16){text})", 16, bits, size)
        if same:
            has = max(32, space(self.words[places[0]]))
            text = self._all(size, has, self.look(places[0]))
        else:
            text, has = self._numbers(places, local)
            if has == 16:
                text, has = self._change(text, 16, 32, size), 32
        text = f"(({text}>>(V{size}_{has}){{{','.join(map(str, ats))}}})&({UNSIGNED[has]}){mask(wide)})"
        return self._change(text, has, bits, size)

    @staticmethod
    def _all(size, bits, text):
        """C for a team that gets the same number."""
        return f"((V{size}_{bits}){{}}+({UNSIGNED[bits]}){text})"

    def _team_value(self, wires, bits, local, signed=False):
        """C for one input of a team. wires: the wires of each member. bits: how many bits the
        numbers of the result get. If the input has more, only the lowest ones are taken."""
        size, one, width = len(wires), UNSIGNED[bits], len(wires[0])
        pieces, fixed, parts = [self.pieces(w) for w in wires], [0] * len(wires), []
        if not signed and len({tuple(tuple(p[1:]) for p in some) for some in pieces}) > 1 and all(forms := [self._stretched(w) for w in wires]):
            return self._stretch(forms, bits, local)
        for k, (place, at, wide, shift) in enumerate(pieces[0]):
            places = [p[k][0] for p in pieces]
            if place is None:
                fixed = [number | p[k][1] << shift for number, p in zip(fixed, pieces)]
                continue
            if shift >= bits:
                continue
            ats = [p[k][1] for p in pieces]
            whole = all(a == 0 and wide == self.words[p] for a, p in zip(ats, places))
            if len(set(ats)) > 1:               # everyone takes other bits
                text = self._other_bits(places, ats, wide, bits, local)
            elif len(set(places)) == 1:         # the same number for all
                text = self.look(place)
                text = f"({text}>>{at})" if at else text
                text = text if whole else f"({text}&{mask(wide)})"
                text = self._all(size, bits, text)
            else:
                text, has = self._numbers(places, local)
                if has > bits and at:
                    text, at = f"({text}>>({UNSIGNED[has]}){at})", 0
                text = self._change(text, has, bits, size)
                text = f"({text}>>({one}){at})" if at else text
                text = text if whole or wide >= bits else f"({text}&({one}){mask(wide)})"
            parts.append(f"({text}<<({one}){shift})" if shift else text)
        fixed = [number & (1 << bits) - 1 for number in fixed]
        if len(set(fixed)) > 1:
            parts.append(f"((V{size}_{bits}){{{','.join(f'0x{n:x}ULL' for n in fixed)}}})")
        elif fixed[0] or not parts:
            parts.append(f"((V{size}_{bits}){{}}+({one})0x{fixed[0]:x}ULL)")
        text = parts[0] if len(parts) == 1 else "(" + "|".join(parts) + ")"
        if signed and width < bits:
            return f"((W{size}_{bits})({text}<<({one}){bits - width})>>(i{bits}){bits - width})"
        return f"((W{size}_{bits}){text})" if signed else text

    def _team_cell(self, cells, local):
        """C for the results of a whole team, with space(width of the result) bits each."""
        kind, p, first, out = cells[0]
        size, width = len(cells), self.words[out]
        result = space(width)

        def v(name, bits, signed=False, begin=0, end=None):
            return self._team_value([c[name][begin:end] for _, _, c, _ in cells], bits, local, signed)
        if kind == "read":
            return self._team_read(cells, local)
        wide = max(len(bits) for name, bits in first.items() if name not in OUTPUTS)
        one, V = UNSIGNED[result], f"V{size}_{result}"

        def choose(which, yes, no):
            return f"(({yes}&-{which})|({no}&({which}-({one})1)))"
        if kind == "$mux":
            return choose(v("S", result), v("B", result), v("A", result))
        if kind == "$pmux":
            text = v("A", result)
            for i in range(len(first["S"])):
                text = choose(v("S", result, False, i, i + 1), v("B", result, False, i * width, (i + 1) * width), text)
            return text
        if kind == "$bmux":
            chosen = v("S", result)
            return "(" + "|".join(f"({v('A', result, False, i * width, (i + 1) * width)}&({V})({chosen}==({one}){i}))"
                                  for i in range(1 << len(first["S"]))) + ")"
        logic = {"$logic_not", "$reduce_or", "$reduce_bool", "$logic_and", "$logic_or"}

        def limbs(name, bits):
            return [v(name, bits, False, i, i + 64) for i in range(0, len(first[name]), 64)]

        def yes_or_no(name, bits):
            return f"(({'|'.join(limbs(name, bits))})!=({UNSIGNED[bits]})0)"
        if kind in logic or kind in ("$reduce_and", "$reduce_xor"):
            bits = space(min(64, wide))
            if kind in ("$logic_and", "$logic_or"):
                text = f"({yes_or_no('A', bits)}{'&' if kind == '$logic_and' else '|'}{yes_or_no('B', bits)})"
            elif kind == "$reduce_and":
                text = "(" + "&".join(f"({v('A', bits, False, i, i + 64)}==({UNSIGNED[bits]})"
                                      f"{mask(min(64, len(first['A']) - i))})" for i in range(0, len(first["A"]), 64)) + ")"
            elif kind == "$reduce_xor":
                steps = "".join(f"x^=x>>({UNSIGNED[bits]}){n};" for n in (32, 16, 8, 4, 2, 1) if n < bits)
                text = f"({{V{size}_{bits} x={'^'.join(limbs('A', bits))};{steps}x;}})"
            else:
                text = yes_or_no("A", bits)
                text = f"(~{text})" if kind == "$logic_not" else text
            return self._change(f"((V{size}_{bits}){text}&({UNSIGNED[bits]})1)", bits, result, size)
        both = bool(p.get("A_SIGNED")) and bool(p.get("B_SIGNED", 1))
        compare = {"$eq": "==", "$ne": "!=", "$lt": "<", "$le": "<=", "$gt": ">", "$ge": ">=", "$eqx": "==", "$nex": "!="}
        if kind in compare:
            bits = space(min(64, wide))
            if wide > 64:
                if len(first["A"]) != len(first["B"]) or compare[kind] not in ("==", "!="):
                    raise ValueError("too wide")
                text = "|".join(f"({x}^{y})" for x, y in zip(limbs("A", bits), limbs("B", bits)))
                return self._change(f"((V{size}_{bits})(({text}){compare[kind]}({UNSIGNED[bits]})0)&({UNSIGNED[bits]})1)",
                                    bits, result, size)
            text = f"({v('A', bits, both)}{compare[kind]}{v('B', bits, both)})"
            return self._change(f"((V{size}_{bits}){text}&({UNSIGNED[bits]})1)", bits, result, size)
        limit = f"({one}){mask(width)}"
        if kind in ("$not", "$neg", "$pos"):
            sign = {"$not": "~", "$neg": "-", "$pos": ""}[kind]
            return f"(({V})({sign}{v('A', result, bool(p['A_SIGNED']) and len(first['A']) < result)})&{limit})"
        if kind in ("$shl", "$sshl", "$shr", "$sshr"):
            if wide > 64:
                raise ValueError("too wide")
            bits = max(32, space(wide), result)      # there is no such instruction for 16 bits
            one, V, by = UNSIGNED[bits], f"V{size}_{bits}", v("B", bits)
            signed = p["A_SIGNED"] and kind != "$shr"
            fits = (1 << min(len(first["B"]), 9)) <= bits
            if signed and kind == "$sshr":
                by = by if fits else f"({{{V} b={by};{V} m=({V})(b<({one}){bits});(b&m)|(({one}){bits - 1}&~m);}})"
                text = f"(({V})({v('A', bits, True)}>>(W{size}_{bits}){by})&({one}){mask(width)})"
            else:
                value = f"(({V}){v('A', bits, True)})" if signed else v("A", bits)
                text = f"(({value}{'<<' if kind in ('$shl', '$sshl') else '>>'}%s)&({one}){mask(width)}%s)"
                text = text % ((by, "") if fits else (f"({by}&({one}){bits - 1})", f"&({V})({by}<({one}){bits})"))
            return self._change(text, bits, result, size)
        sums = {"$add": "+", "$sub": "-", "$mul": "*", "$and": "&", "$or": "|", "$xor": "^"}
        if kind in sums:
            return f"(({V})({v('A', result, both)}{sums[kind]}{v('B', result, both)})&{limit})"
        raise ValueError(f"the cell {kind} is not supported")

    def _team_memory(self, cells):
        """The memories of these cells as one team, or None."""
        numbers = tuple(p["memory"] for _, p, _, _ in cells)
        return numbers if self.memory_team.get(numbers[0]) == numbers else None

    def _team_read(self, cells, local):
        size, wires = len(cells), [c["ADDR"] for _, _, c, _ in cells]
        memory = self.memories[cells[0][1]["memory"]]
        bits, has = space(memory["width"]), 8 * {"byte": 1, "ushort": 2, "uint": 4, "ulong": 8}[holder(memory["width"])]
        inside = f"<{memory['size']}" if memory["size"] < memory["span"] else ""
        team = self._team_memory(cells)
        if team and all(w == wires[0] for w in wires):
            text = self._change(f"(*(U{size}_{has}*)(m{team[0]}+a*{size}))", has, bits, size)
            text = f"a{inside}?{text}:(V{size}_{bits}){{}}" if inside else text
            return f"({{ulong a={self.value(wires[0])};{text};}})"
        wide = max(32, space(len(wires[0])))
        texts = []
        for k, (_, p, _, _) in enumerate(cells):
            text = f"({UNSIGNED[bits]}){self.peek(p['memory'], f'(ulong)a[{k}]')}"
            texts.append(f"a[{k}]{inside}?{text}:0" if inside else text)
        return f"({{V{size}_{wide} a={self._team_value(wires, wide, local)};(V{size}_{bits}){{{','.join(texts)}}};}})"

    # ---- Writing the program ----

    def _blocks(self, cells):
        """Cut the cells into blocks. All have the same conditions, and are teams of one size."""
        blocks, last = [], None
        for unit in self._units([out for *_, out in cells], self.cell_team):
            unit = [cells[i] for i in unit]
            like = self.only[unit[0][3]], len(unit)
            if like != last or len(blocks[-1]) == BLOCK:
                blocks.append([])
            blocks[-1].append(unit)
            last = like
        return blocks

    def _in_order(self, registers):
        """Registers change in their own places, one block after the other. So a register that
        takes the number of another one must come first. Returns blocks of teams."""
        units = self._units([place for place, _ in registers], self.register_team)
        maker = {registers[i][0]: n for n, unit in enumerate(units) for i in unit}
        after = [{maker[u] for i in unit for u in self._uses(registers[i][1]) if u in maker} - {n}
                 for n, unit in enumerate(units)]
        before = [0] * len(units)
        for others in after:
            for n in others:
                before[n] += 1
        ready, groups = collections.defaultdict(list), []
        for n, waits in enumerate(before):
            if not waits:
                ready[len(units[n])].append(n)
        while ready:
            size = max(ready, key=lambda s: len(ready[s]))
            group = ready.pop(size)
            for i in range(0, len(group), REGISTERS):
                groups.append(group[i:i + REGISTERS])
            for n in group:
                for other in after[n]:
                    before[other] -= 1
                    if not before[other]:
                        ready[len(units[other])].append(other)
        # Some registers swap numbers in a circle. One block reads everything before it writes.
        circle = [n for n, waits in enumerate(before) if waits]
        groups += [circle] if circle else []
        return [[[registers[i] for i in units[n]] for n in group] for group in groups]

    def _part(self, me, cells, memories, registers, elsewhere):
        blocks, groups = self._blocks(cells), self._in_order(registers)
        memories = [[memories[i] for i in unit] for unit in self._units(memories, self.memory_team)]
        first_write = -(-len(blocks) // 64) * 64
        first_group = first_write + -(-len(memories) // 64) * 64
        total = first_group + len(groups)
        flag_words = -(-total // 64)
        everything = [*range(len(blocks)), *range(first_write, first_write + len(memories)), *range(first_group, total)]

        def masks(wake):
            words = {}
            for b in wake:
                words[b // 64] = words.get(b // 64, 0) | 1 << b % 64
            return sorted(words.items())

        def marks(wake):
            return "".join(f"w[{k}]|=0x{m:x}ULL;" for k, m in masks(wake))
        readers, memory_readers = [set() for _ in self.words], collections.defaultdict(set)
        used = []           # places in the order in which the blocks look at them

        def reads(b, bits):
            for u in sorted(self._uses(bits)):
                readers[u].add(b)
                used.append(u)
        for b, block in enumerate(blocks):
            reads(b, [bit for bit, _ in self.only[block[0][0][3]]])
            for kind, p, c, out in (cell for unit in block for cell in unit):
                if kind == "read":
                    memory_readers[p["memory"]].add(b)
                for k, bits in c.items():
                    if k not in OUTPUTS:
                        reads(b, bits)
                used.append(out)
        for i, unit in enumerate(memories):
            for bits in (bits for m in unit for write in self.memories[m]["writes"] for bits in write):
                reads(first_write + i, bits)
        for g, group in enumerate(groups):
            for place, d in (register for unit in group for register in unit):
                reads(first_group + g, d)
                used.append(place)
        seen = {u for bits in self.outputs.values() for u in self._uses(bits)}
        if me == 0:
            used += sorted(seen) + [p[0] for p in self.inputs.values()]
        words = self._give_places(me, used)
        where = self.parts[me]

        def store(results):
            """Save the numbers (places, readers) of a block, and wake the blocks that look at
            those that changed. Those with the same readers share one question "did it change?"."""
            together, text = {}, ""
            for places, wake in results:
                together.setdefault(tuple(sorted(wake)), []).append(places)
            for wake, numbers in together.items():
                saves, changed = "", {}
                for places in numbers:
                    here = self.look(places[0]) if len(places) == 1 else self._numbers(places, ())[0]
                    saves += f"{here}=t{places[0]};"
                    like = (len(places), space(self.words[places[0]])) if len(places) > 1 else None
                    changed.setdefault(like, []).append(f"(t{places[0]}^{here})")
                if not wake:
                    text += saves
                    continue
                asks = "|".join(f"({'|'.join(all_)})" if like is None else f"(ulong)Any({'|'.join(all_)})"
                                for like, all_ in changed.items())
                flags = masks(wake)
                if len(flags) == 1:             # without a jump, that the processor could guess wrong
                    text += f"d=0ULL-(ulong)(({asks})!=0);{saves}w[{flags[0][0]}]|=d&0x{flags[0][1]:x}ULL;"
                else:
                    text += f"if(({asks})!=0){{{saves}{marks(wake)}}}"
            return text + "}\n"

        def begin(b):
            return f"static void B{me}_{b}(ulong*restrict s,ulong*restrict w){{ulong d;\n"
        lines = []
        for b, block in enumerate(blocks):
            lines.append(begin(b))
            rests = "||".join(f"{self.value([bit])}{'==' if yes else '!='}0" for bit, yes in self.only[block[0][0][3]])
            lines.append(f"if({rests})return;\n" if rests else "")
            local, results = set(), []
            for unit in block:
                places = [out for *_, out in unit]
                if len(unit) == 1:
                    lines.append(f"ulong t{places[0]}={self.cell(*unit[0][:3], local)};\n")
                else:
                    kind = f"V{len(unit)}_{space(self.words[places[0]])}"
                    lines.append(f"{kind} t{places[0]}={self._team_cell(unit, local)};\n")
                local.add(places[0])
                others = set().union(*(readers[place] for place in places)) - {b}
                if others or seen & set(places):
                    results.append((places, others))
            lines.append(store(results))
        for i, unit in enumerate(memories):
            lines.append(begin(first_write + i) + "ulong n,e,a;")
            write = self._team_write if len(unit) > 1 else self._write
            lines.append(write(unit, marks(set().union(*(memory_readers[m] for m in unit)))) + "}\n")
        for g, group in enumerate(groups):
            lines.append(begin(first_group + g))
            sends, results = [], []
            for unit in group:
                places = [place for place, _ in unit]
                results.append((places, set().union(*(readers[place] for place in places))))
                goes = {t: [place if t in elsewhere.get(place, ()) else -1 for place in places] for t in range(8)}
                goes = {t: names for t, names in goes.items() if max(names) >= 0}
                if len(unit) == 1:
                    lines.append(f"ulong t{places[0]}={self.value(unit[0][1])};\n")
                    if goes:
                        sends.append(f"if(t{places[0]}!={self.look(places[0])}){{" + "".join(
                            f"Out{me}[{t}][0]={places[0]};Out{me}[{t}][1]=t{places[0]};Out{me}[{t}]+=2;" for t in goes) + "}\n")
                    continue
                bits = space(self.words[places[0]])
                lines.append(f"V{len(unit)}_{bits} t{places[0]}={self._team_value([d for _, d in unit], bits, ())};\n")
                if goes:
                    sends.append(f"{{V{len(unit)}_{bits} n=t{places[0]},o={self._numbers(places, ())[0]};if(Any(n^o)){{"
                                 + "".join(f"static const int p{t}[]={{{','.join(map(str, names))}}};ulong*q{t}=Out{me}[{t}];"
                                           f"for(int l=0;l<{len(unit)};l++){{q{t}[0]=p{t}[l];q{t}[1]=n[l];"
                                           f"q{t}+=2*(p{t}[l]>=0&&n[l]!=o[l]);}}Out{me}[{t}]=q{t};"
                                           for t, names in goes.items()) + "}}\n")
            lines += sends + [store(results)]

        def loop(k, once):
            """Run the blocks of flag word k that must run, from the first to the last. Cells can wake
            later ones in this tick, but memories and registers only wake blocks for the next one.
            One question for each block is quicker than jumping to the right one: the processor
            guesses these answers well, because most are the same as in the tick before."""
            asked = "x" if once else f"w[{k}]"
            runs = "".join(f"if({asked}&{1 << b % 64}ULL)B{me}_{b}(s,w);\n" for b in everything if b // 64 == k)
            return f"x=w[{k}];w[{k}]=0;" + runs if once else runs + f"w[{k}]=0;\n"
        loops = [loop(k, k * 64 >= first_write) for k in range(flag_words)]
        cells_run = "".join(loops[:first_write // 64])
        # What to wake when a number arrives: see turbo.py. Where: the place of the number.
        lists, begins = [0], [0] * len(self.words)
        others = [p[0] for p in self.inputs.values()] + [p for p, who in elsewhere.items() if me in who]
        for place in others:
            begins[place] = len(lists)
            found = masks(readers[place])
            lists += [len(found), *(x for pair in found for x in pair)]
        spots, sizes = [-1] * len(self.words), [64] * len(self.words)
        for place, (at, bits, member) in where.items():
            spots[place], sizes[place] = at * 64 // (bits or 64) + member, bits or 64
        kinds = {unit[0]: holder(self.memories[unit[0]]["width"]) for unit in memories}
        arrays = "".join(f"static {kinds[u[0]]} A{me}_{u[0]}[{self.memories[u[0]]['size'] * len(u)}] __attribute__((aligned(64)));\n"
                         + "".join(f"#define m{m} (A{me}_{u[0]}+{k})\n" for k, m in enumerate(u)) for u in memories)
        flat = [m for unit in memories for m in unit]
        starts = "".join(f"{self.look(p)[8:-1] if where[p][1] else self.look(p)}={v}ULL;"
                         for p, v in self.start.items() if p in where)
        starts += "".join(f"{self.peek(m, k)}={v};" for m in flat for k, v in enumerate(self.memories[m]["start"])
                          if v and len(self.memories[m]["start"]) <= 64)
        body = "".join(lines) + f"""OUT void Cells{me}(void){{ulong*s=S{me},*w=W{me},x;
{cells_run}}}
OUT void Tick{me}(void){{ulong*s=S{me},*w=W{me},x;
{"".join(loops)}}}
OUT void Wake{me}(void){{ulong*w=W{me};{marks(everything)}}}
OUT void Put{me}(int place,ulong value){{int at=Spots{me}[place];ulong*s=S{me},*w=W{me};
if(at<0)return;
if(Sizes{me}[place]==64){{if(s[at]==value)return;s[at]=value;}}
else if(Sizes{me}[place]==32){{if(((uint*)s)[at]==value)return;((uint*)s)[at]=value;}}
else{{if(((ushort*)s)[at]==value)return;((ushort*)s)[at]=value;}}
const ulong*l=Lists{me}+Begins{me}[place];for(int n=*l++;n>0;n--,l+=2)w[l[0]]|=l[1];}}
{self._run() if me == 0 else ""}OUT void Take{me}(ulong*box){{ulong n=box[0];for(box++;n>0;n--,box+=2)Put{me}(box[0],box[1]);}}
OUT void*Begin{me}(int what){{ulong*s=S{me};switch(what){{case 0:{starts}Wake{me}();return s;case 1:return Out{me};
{"".join(f"case {2 + k}:return m{m};" for k, m in enumerate(flat))}}}return 0;}}
"""
        body = re.sub(r"\bChip\.Odd\b", "Odd", body).replace("Math.Min(", "Least(").replace("long.MinValue", "((i64)1<<63)")
        body = re.sub(r"(0x[0-9a-f]+|\b\d+)(U?)L\b", r"\1\2LL", body)
        body = re.sub(r"\blong\b", "i64", body)
        undo = "".join(f"#undef m{m}\n" for m in flat)
        self.c += [f"""static ulong S{me}[{words + 8}] __attribute__((aligned(64))),W{me}[{flag_words + 1}];static ulong*Out{me}[8];
static const ulong Lists{me}[]={{{",".join(f"{x}ULL" for x in lists)}}};
static const int Begins{me}[]={{{",".join(map(str, begins))}}},Spots{me}[]={{{",".join(map(str, spots))}}};
static const byte Sizes{me}[]={{{",".join(map(str, sizes))}}};
{arrays}{body}{undo}"""]
        call = f'[DllImport("{self.library}"),System.Security.SuppressUnmanagedCodeSecurity]static extern '
        return f"""unsafe sealed class Part{me}{{
public readonly ulong*S=(ulong*)Begin{me}(0);readonly ulong**Out=(ulong**)Begin{me}(1);
{"".join(f"public readonly {holder(self.memories[m]['width'])}*m{m}=({holder(self.memories[m]['width'])}*)Begin{me}({2 + k});"
         for k, m in enumerate(flat))}
{"".join(f"public ulong*Out{t}{{get{{return Out[{t}];}}set{{Out[{t}]=value;}}}}" for t in range(8))}
{call}void*Begin{me}(int what);
{call}void Tick{me}();{call}void Cells{me}();{call}void Wake{me}();
{call}int Go{me}(int most);public int Go(int most){{return Go{me}(most);}}
{call}void Put{me}(int place,ulong value);{call}void Take{me}(ulong*box);
public void Tick(){{Tick{me}();}}public void Cells(){{Cells{me}();}}public void Wake(){{Wake{me}();}}
public void Put(int place,ulong value){{Put{me}(place,value);}}public void Take(ulong*box){{Take{me}(box);}}
}}
"""

    def _run(self):
        """C to make many ticks without going back to the host each time."""
        before = "".join(f"ulong b{i}={self.value(self.outputs[n])};" for i, n in enumerate(self.stops))
        same = "".join(f"&&{self.value(self.outputs[n])}==b{i}" for i, n in enumerate(self.stops))
        return f"OUT int Go0(int most){{ulong*s=S0;{before}int n=0;do{{Tick0();n++;}}while(n<most{same});return n;}}\n"

    def _go(self, threads):
        return "int n=P0.Go(most);Ticks+=n;return n;" if threads == 1 else ""

    def _write(self, unit, wakes):
        """C to write into one memory."""
        (m,), text = unit, ""
        memory = self.memories[m]
        limit = f"&&a<{memory['size']}" if memory["size"] < memory["span"] else ""
        for enable, at, data in memory["writes"]:
            text += (f"e={self.value(enable)};if(e!=0){{a={self.value(at)};if(a<{memory['span']}ULL{limit})"
                     f"{{n=(m{m}[a]&~e)|({self.value(data)}&e);if(n!=m{m}[a]){{m{m}[a]=n;{wakes}}}}}}}\n")
        return text

    def _team_write(self, unit, wakes):
        """C to write into the memories of a team."""
        memory, size, text = self.memories[unit[0]], len(unit), ""
        bits, kind = space(memory["width"]), holder(memory["width"])
        has, V = 8 * {"byte": 1, "ushort": 2, "uint": 4, "ulong": 8}[kind], f"V{size}_{bits}"
        inside = f"<{memory['size']}" if memory["size"] < memory["span"] else ">=0"
        for w in range(len(memory["writes"])):
            enable, at, data = ([self.memories[m]["writes"][w][k] for m in unit] for k in range(3))
            text += f"{{{V} E={self._team_value(enable, bits, ())};if(Any(E)){{{V} D={self._team_value(data, bits, ())};\n"
            if all(a == at[0] for a in at):
                text += (f"a={self.value(at[0])};if(a{inside}){{U{size}_{has}*q=(U{size}_{has}*)(m{unit[0]}+a*{size});"
                         f"{V} o={self._change('(*q)', has, bits, size)},N=(o&~E)|(D&E);"
                         f"if(Any(N^o)){{*q={f'__builtin_convertvector(N,U{size}_{has})'};{wakes}}}}}}}}}\n")
            else:
                wide = max(32, space(len(at[0])))
                text += (f"V{size}_{wide} A={self._team_value(at, wide, ())};d=0;for(int l=0;l<{size};l++)if(E[l]!=0&&A[l]{inside}){{"
                         f"{kind}*q=m{unit[0]}+(ulong)A[l]*{size}+l;n=(*q&~(ulong)E[l])|(D[l]&E[l]);d|=n^*q;*q=n;}}"
                         f"if(d!=0){{{wakes}}}}}}}\n")
        return text

    def source(self, threads=1, busy="", library="chip.dll"):
        """Returns C# as in turbo.py. Then self.program() is the C that belongs to it."""
        self.c, self.library = [], library
        return super().source(threads, busy)

    def program(self):
        kinds = "".join(f"typedef {UNSIGNED[b]} V{n}_{b} __attribute__((vector_size({n * b // 8}),aligned({min(32, n * b // 8)})));"
                        f"typedef i{b} W{n}_{b} __attribute__((vector_size({n * b // 8}),aligned({min(32, n * b // 8)})));"
                        f"typedef {UNSIGNED[b]} U{n}_{b} __attribute__((vector_size({n * b // 8}),aligned(1)));\n"
                        for n in SIZES for b in UNSIGNED)
        return HEAD + kinds + "".join(self.c)


def compile_c(source, library):
    """Turn the C file into a library for this computer's own processor."""
    result = subprocess.run([str(COMPILER), "-shared", "-O2", "-march=native", "-fwrapv", "-fno-strict-aliasing", "-w",
                             "-o", str(library), str(source)], capture_output=True, text=True, cwd=PROJECT)
    if result.returncode:
        raise RuntimeError(f"the C compiler failed:\n{result.stderr[-3000:]}")
