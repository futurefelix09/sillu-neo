"""Turbo: our own fast simulator for the Verilog chip.

1. Yosys turns the Verilog into a list of cells (adders, choices, registers, memories).
2. This file turns that list into a C# program. Cells are sorted so that every number is
   ready before it is used, and cut into small blocks. A block only runs when one of its
   inputs has changed, so the parts of the chip that rest cost almost nothing. One bit per
   block remembers that, so the program can go straight to the next block that must run.
   Choices are calculated without jumps, because a processor often guesses jumps wrong.
   Cells whose result is not used in this tick rest too, for example when a register keeps
   its old number.
3. Several threads can share the work. Each one has a part of the registers and everything
   that these need. After each tick they tell each other which registers have changed.
4. The C# compiler that comes with Windows turns that into a normal program.

If there is also a C compiler, then hardware/turbo_c.py makes a program that is even faster.

It simulates the real circuits tick by tick, like Icarus Verilog, but it only knows 0 and
1 (Icarus also knows "unknown"), and only designs with one clock.
"""
import hashlib
import heapq
import json
import os
import subprocess
import tempfile
from pathlib import Path

from .verilog import BUILD, PROJECT, run_tool

COMPILER = Path(os.environ.get("WINDIR", "C:/Windows")) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
# .NET translates a program once more when it starts, and its newer translator sometimes makes a
# mistake in programs as long as ours: one number in millions was wrong, and a story stopped.
# The older one does it right, and is only about 9% slower. A file next to the program chooses it.
OLDER = '<configuration><runtime><useLegacyJit enabled="1"/></runtime></configuration>'
BLOCK = 48          # cells in one block, at most
SEND = 3            # telling another thread about a register costs as much as so many cells
REGISTERS = 16      # registers in one block
OUTPUTS = {"Y", "Q", "RD_DATA"}


def mask(width):
    return f"0x{(1 << width) - 1:x}UL"


def holder(width):
    """The smallest number in C# with so many bits. Small memories fit in the PC's fast one."""
    return next(name for bits, name in ((8, "byte"), (16, "ushort"), (32, "uint"), (64, "ulong")) if width <= bits)


class Design:
    """Turns one netlist into C#. Every number up to 64 bits wide gets a place in s[]."""

    stops = ()              # outputs: chip.Go(n) makes n ticks, but stops when one of these changes
    rest_together = 12      # cells rest together if so many have the same conditions. 0: they never rest

    def __init__(self, module, clock="clk"):
        self.words = []              # width of each place
        self.home = {}               # wire -> (place, bit)
        self.clock = module["ports"][clock]["bits"][0]
        self.inputs, self.registers, self.memories, cells = {}, [], [], []
        self.made_by = {}            # place -> the name that Yosys gave to what makes this number
        for name, port in module["ports"].items():
            if port["direction"] == "input" and name != clock:
                self.inputs[name] = self._place(port["bits"])
        for name, cell in module["cells"].items():
            kind, begin = cell["type"], len(self.words)
            if kind == "$scopeinfo":
                continue
            p = {k: int(v, 2) if set(v) <= {"0", "1"} and v else v for k, v in cell["parameters"].items()}
            c = cell["connections"]
            if kind == "$dff":
                if c["CLK"] != [self.clock] or not p["CLK_POLARITY"]:
                    raise ValueError(f"{name}: only one clock is supported")
                for i in range(0, len(c["Q"]), 64):
                    self.registers.append((self._place(c["Q"][i:i + 64])[0], c["D"][i:i + 64]))
            elif kind == "$mem_v2":
                self._memory(cell["parameters"], p, c, cells)
            else:
                out = c["Y"]
                if len(out) <= 64:
                    cells.append((kind, p, c, self._place(out)[0]))
                elif kind == "$mux":  # too wide for one place, so cut it
                    for i in range(0, len(out), 64):
                        part = {k: c[k][i:i + 64] for k in "ABY"} | {"S": c["S"]}
                        cells.append((kind, p, part, self._place(part["Y"])[0]))
                elif kind == "$bmux":
                    for i in range(0, len(out), 64):
                        rows = range(0, len(c["A"]), len(out))
                        part = {"A": [bit for r in rows for bit in c["A"][r:r + len(out)][i:i + 64]],
                                "S": c["S"], "Y": out[i:i + 64]}
                        cells.append((kind, p, part, self._place(part["Y"])[0]))
                else:
                    raise ValueError(f"{name}: {kind} is too wide")
            self.made_by.update(dict.fromkeys(range(begin, len(self.words)), name))
        self.cells = cells
        self.outputs = {name: port["bits"] for name, port in module["ports"].items()
                        if port["direction"] == "output"}
        self.names = {name.lstrip("\\"): net["bits"] for name, net in module["netnames"].items()}
        self.start = {}
        for net in module["netnames"].values():
            for bit, value in zip(net["bits"], reversed(net["attributes"].get("init", ""))):
                if value == "1" and bit in self.home:
                    place, at = self.home[bit]
                    self.start[place] = self.start.get(place, 0) | 1 << at
        # Teams: cells, registers or memories that do the same with other numbers, so that one
        # instruction can do them together. This class has none, but see hardware/turbo_c.py.
        self.cell_team, self.register_team, self.memory_team = {}, {}, {}
        self._find_teams()
        self._sort()

    def _find_teams(self):
        pass

    @staticmethod
    def _units(things, team):
        """Join the things of one team: [[1st, 2nd, ...], [alone], ...]. things: names, in order.
        Returns lists of positions in things."""
        at, units = {name: i for i, name in enumerate(things)}, []
        for i, name in enumerate(things):
            if name not in team:
                units.append([i])
            elif team[name][0] == name:
                units.append([at[other] for other in team[name]])
        return units

    def _place(self, bits):
        """Give these wires places. Returns the places, up to 64 bits in each."""
        places = []
        for i in range(0, len(bits), 64):
            for at, bit in enumerate(bits[i:i + 64]):
                self.home[bit] = len(self.words), at
            places.append(len(self.words))
            self.words.append(len(bits[i:i + 64]))
        return places

    def _memory(self, raw, p, c, cells):
        width, abits = p["WIDTH"], p["ABITS"]
        if width > 64 or "1" in raw["RD_CLK_ENABLE"] or p["OFFSET"]:
            raise ValueError(f"memory {p['MEMID']} is not supported")
        number = len(self.memories)
        init = raw.get("INIT", "")
        init = init.replace("x", "0")
        start = [int(init[max(0, len(init) - (i + 1) * width):len(init) - i * width] or "0", 2)
                 for i in range(p["SIZE"])] if "1" in init else []
        writes = [(c["WR_EN"][i * width:(i + 1) * width], c["WR_ADDR"][i * abits:(i + 1) * abits],
                   c["WR_DATA"][i * width:(i + 1) * width]) for i in range(p["WR_PORTS"])]
        self.memories.append(dict(name=p["MEMID"].lstrip("\\"), size=p["SIZE"], width=width,
                                  start=start, writes=writes, span=1 << abits, readers=[]))
        for i in range(p["RD_PORTS"]):
            part = {"ADDR": c["RD_ADDR"][i * abits:(i + 1) * abits]}
            out = self._place(c["RD_DATA"][i * width:(i + 1) * width])[0]
            cells.append(("read", {"memory": number}, part, out))

    # ---- Writing C# ----

    def pieces(self, bits):
        """Join wires that lie next to each other: [(place or None, first bit, width, shift)]."""
        result, at = [], 0
        for bit in bits:
            place, where = (None, int(bit == "1")) if isinstance(bit, str) else self.home[bit]
            if result:
                last = result[-1]
                if place is not None and last[0] == place and last[1] + last[2] == where:
                    last[2] += 1
                    at += 1
                    continue
            result.append([place, where, 1, at])
            at += 1
        return result

    def look(self, place):
        """C# for the number in this place."""
        return f"s[{place}]"

    def peek(self, memory, at):
        """C# for one number of a memory."""
        return f"m{memory}[{at}]"

    def value(self, bits, local=()):
        """C# for these wires, as one number."""
        if len(bits) > 64:
            raise ValueError("too wide")
        constant, parts = 0, []
        for place, first, width, shift in self.pieces(bits):
            if place is None:
                constant |= first << shift
                continue
            text = f"t{place}" if place in local else self.look(place)
            if first:
                text = f"({text}>>{first})"
            if first + width < self.words[place]:
                text = f"({text}&{mask(width)})"
            parts.append(f"({text}<<{shift})" if shift else text)
        if constant or not parts:
            parts.append(f"0x{constant:x}UL")
        return parts[0] if len(parts) == 1 else "(" + "|".join(parts) + ")"

    def signed(self, bits, local):
        if all(isinstance(bit, str) for bit in bits):  # a fixed number
            number = sum(1 << i for i, bit in enumerate(bits) if bit == "1")
            number -= (bits[-1] == "1") << len(bits)
            return "long.MinValue" if number == -1 << 63 else f"({number}L)"
        gap = 64 - len(bits)
        text = self.value(bits, local)
        return f"((long)({text}<<{gap})>>{gap})" if gap else f"((long){text})"

    def cell(self, kind, p, c, local):
        """C# for the output of one cell."""
        def v(name):
            return self.value(c[name], local)

        def limbs(name):
            return [c[name][i:i + 64] for i in range(0, len(c[name]), 64)]
        if kind == "read":
            size, span = self.memories[p["memory"]]["size"], self.memories[p["memory"]]["span"]
            at = v("ADDR")
            text = f"(ulong){self.peek(p['memory'], at)}"
            return text if size == span else f"({at}<{size}?{text}:0UL)"
        width = len(c["Y"])
        def choose(which, yes, no):
            """yes if which is 1, no if it is 0."""
            parts = [f"({text}&({mask_}))" for text, mask_ in ((yes, f"0UL-{which}"), (no, f"{which}-1UL"))
                     if text != "0x0UL"]
            return f"({'|'.join(parts)})" if parts else "0x0UL"

        def one_if_any(texts, size):
            """1 if one of these numbers is not 0. size: bits of the widest."""
            joined = "(" + "|".join(texts) + ")"
            return joined if size == 1 else f"((0UL-{joined})>>63)" if size < 64 else f"({joined}!=0?1UL:0UL)"

        if kind == "$mux":
            return choose(v("S"), v("B"), v("A"))
        if kind == "$pmux":
            text = v("A")
            for i, bit in enumerate(c["S"]):
                text = choose(self.value([bit], local), self.value(c["B"][i * width:(i + 1) * width], local), text)
            return text
        if kind == "$bmux":
            count, chosen = 1 << len(c["S"]), v("S")
            choices = [self.value(c["A"][i * width:(i + 1) * width], local) for i in range(count)]
            text = choices[-1]
            for i in range(count - 1):
                text = f"({chosen}=={i}?{choices[i]}:{text})"
            return text
        if kind in ("$logic_not", "$reduce_or", "$reduce_bool"):
            any_ = one_if_any([self.value(x, local) for x in limbs("A")], min(64, len(c["A"])))
            return f"({any_}^1UL)" if kind == "$logic_not" else any_
        if kind == "$reduce_and":
            return "(" + "&&".join(f"{self.value(x, local)}=={mask(len(x))}" for x in limbs("A")) + "?1UL:0UL)"
        if kind == "$reduce_xor":
            return f"Chip.Odd({'^'.join(self.value(x, local) for x in limbs('A'))})"
        if kind in ("$logic_and", "$logic_or"):
            a, b = (one_if_any([self.value(x, local) for x in limbs(k)], min(64, len(c[k]))) for k in "AB")
            return f"({a}{'&' if kind == '$logic_and' else '|'}{b})"
        both = bool(p.get("A_SIGNED")) and bool(p.get("B_SIGNED", 1))
        if kind in ("$not", "$neg", "$pos"):
            a = self.signed(c["A"], local) if p["A_SIGNED"] else f"(long){v('A')}"
            sign = {"$not": "~", "$neg": "-", "$pos": ""}[kind]
            return f"((ulong)({sign}({a}))&{mask(width)})"
        compare = {"$eq": "==", "$ne": "!=", "$lt": "<", "$le": "<=", "$gt": ">", "$ge": ">=",
                   "$eqx": "==", "$nex": "!="}
        if kind in compare:
            sizes = len(c["A"]), len(c["B"])
            sign = compare[kind]
            if max(sizes) > 64 and sizes[0] == sizes[1] and sign in ("==", "!="):
                a, b = ([self.value(x, local) for x in limbs(k)] for k in "AB")
                return f"(({'|'.join(f'({x}^{y})' for x, y in zip(a, b))}){sign}0UL?1UL:0UL)"
            if max(sizes) < 63 and sign in ("==", "!=") and (not both or sizes[0] == sizes[1]):
                a, b = v("A"), v("B")
                return f"((({a}^{b})-1UL)>>63)" if sign == "==" else f"((0UL-({a}^{b}))>>63)"
            if max(sizes) < 63 and sign not in ("==", "!="):
                a, b = (self.signed(c[k], local) if both else f"(long){v(k)}" for k in "AB")
                if sign in (">", "<="):
                    a, b = b, a
                less = f"((ulong)({a}-{b})>>63)"
                return less if sign in ("<", ">") else f"({less}^1UL)"
            if both:
                a, b = self.signed(c["A"], local), self.signed(c["B"], local)
            else:
                a, b = v("A"), v("B")
            return f"({a}{compare[kind]}{b}?1UL:0UL)"
        if kind in ("$shl", "$sshl"):
            a = f"(ulong){self.signed(c['A'], local)}" if p["A_SIGNED"] else v("A")
            return f"({v('B')}<64?(({a})<<(int){v('B')})&{mask(width)}:0UL)"
        if kind == "$shr" or kind == "$sshr" and not p["A_SIGNED"]:
            return f"({v('B')}<64?({v('A')}>>(int){v('B')})&{mask(width)}:0UL)"
        if kind == "$sshr":
            return f"((ulong)({self.signed(c['A'], local)}>>(int)Math.Min(63UL,{v('B')}))&{mask(width)})"
        sums = {"$add": "+", "$sub": "-", "$mul": "*", "$and": "&", "$or": "|", "$xor": "^"}
        if kind in sums:
            a, b = ((f"(ulong){self.signed(c[k], local)}" if both else v(k)) for k in "AB")
            text = f"({a}{sums[kind]}{b})"
            plain = kind in ("$and", "$or", "$xor") and not both and max(len(c["A"]), len(c["B"])) <= width
            return text if plain else f"({text}&{mask(width)})"
        raise ValueError(f"the cell {kind} is not supported")

    def _uses(self, bits):
        return {self.home[b][0] for b in bits if not isinstance(b, str)}

    def _sort(self):
        """Put the cells in an order where every input is ready, neighbours together."""
        units = self._units([out for *_, out in self.cells], self.cell_team)
        maker = {self.cells[i][3]: n for n, unit in enumerate(units) for i in unit}
        needs = [{maker[u] for i in unit for k, bits in self.cells[i][2].items() if k not in OUTPUTS
                  for u in self._uses(bits) if u in maker} for unit in units]
        order, state = [], [0] * len(units)
        roots = [u for _, d in self.registers for u in sorted(self._uses(d))]
        roots += [u for m in self.memories for w in m["writes"] for bits in w for u in sorted(self._uses(bits))]
        roots += [u for bits in self.outputs.values() for u in self._uses(bits)] + sorted(maker)
        for root in roots:
            if root not in maker or state[maker[root]] == 2:
                continue
            stack = [(maker[root], iter(sorted(needs[maker[root]])))]
            state[maker[root]] = 1
            while stack:
                cell, rest = stack[-1]
                for other in rest:
                    if state[other] == 1:
                        raise ValueError("the design has a loop without a register")
                    if state[other] == 0:
                        state[other] = 1
                        stack.append((other, iter(sorted(needs[other]))))
                        break
                else:
                    stack.pop()
                    state[cell] = 2
                    order.append(cell)
        self.cells = [self.cells[i] for n in order for i in units[n]]
        self._rest()

    def _rest(self):
        """Find cells that can rest. If a choice does not take a number, or a memory does not
        write, then nobody needs that number in this tick, and all that only leads to it.
        self.only[output of a cell] = [(wire, 0 or 1), ...]: it is only needed if all these are
        true. Such cells look at these wires too, so they wake up when that changes."""
        if not self.rest_together:
            self.only = {out: [] for *_, out in self.cells}
            return
        units = self._units([out for *_, out in self.cells], self.cell_team)
        maker = {self.cells[i][3]: n for n, unit in enumerate(units) for i in unit}
        always = frozenset()
        direct = [bits for _, bits in self.registers] + list(self.outputs.values())

        def conditions(allowed, forced):
            """For each cell (or team) its conditions, and None if nobody uses it."""
            found = [None] * len(units)

            def need(bits, when):
                for u in self._uses(bits):
                    i = maker.get(u)
                    if i is not None:
                        found[i] = when if found[i] is None else found[i] & when
            for bits in direct:
                need(bits, always)
            for m in self.memories:
                for enable, at, data in m["writes"]:
                    need(enable, always)
                    one = set(enable)
                    when = frozenset([(enable[0], 1)]) if len(one) == 1 and not isinstance(enable[0], str) else always
                    need(at, when)
                    need(data, when)
            for i in reversed(range(len(units))):
                mine = found[i] or always
                if mine and allowed is not None and mine not in allowed:
                    smaller = [a for a in allowed if a < mine]
                    mine = max(smaller, key=lambda a: (len(a), allowed[a], sorted(a)), default=always)
                if i in forced:
                    mine = always
                found[i] = mine
                for kind, _, c, _ in (self.cells[one] for one in units[i]):
                    for k, bits in c.items():
                        if k not in OUTPUTS:
                            choice = kind == "$mux" and k in "AB" and not isinstance(c["S"][0], str)
                            need(bits, mine | {(c["S"][0], int(k == "B"))} if choice else mine)
            return found
        first = conditions(None, ())
        counts = {}
        for one in first:
            counts[one] = counts.get(one, 0) + 1
        allowed, forced = {one: n for one, n in counts.items() if one and n >= self.rest_together}, set()
        while True:
            only = conditions(allowed, forced)
            needs = [{maker[u] for one in unit for k, bits in self.cells[one][2].items() if k not in OUTPUTS
                      for u in self._uses(bits) if u in maker}
                     | {maker[u] for u in self._uses([bit for bit, _ in when]) if u in maker}
                     for unit, when in zip(units, only)]
            after, waits = [[] for _ in needs], [len(n) for n in needs]
            for i, others in enumerate(needs):
                for other in others:
                    after[other].append(i)
            # Put them in order again, and those with the same conditions together.
            ready, order, now = {}, [], (always, 1)
            like = [(when, len(unit)) for when, unit in zip(only, units)]
            for i, n in enumerate(waits):
                if not n:
                    heapq.heappush(ready.setdefault(like[i], []), i)
            while ready:
                if now not in ready:
                    now = max(ready, key=lambda when: (len(ready[when]), -ready[when][0]))
                i = heapq.heappop(ready[now])
                if not ready[now]:
                    del ready[now]
                order.append(i)
                for other in after[i]:
                    waits[other] -= 1
                    if not waits[other]:
                        heapq.heappush(ready.setdefault(like[other], []), other)
            if len(order) == len(units):
                break
            forced |= {i for i, n in enumerate(waits) if n and only[i]}     # they wait in a circle
        self.only = {self.cells[i][3]: sorted(only[n]) for n in order for i in units[n]}
        self.cells = [self.cells[i] for n in order for i in units[n]]

    def _blocks(self, cells):
        """Cut the cells into blocks. All cells in a block have the same conditions."""
        blocks = []
        for cell in cells:
            if not blocks or len(blocks[-1]) == BLOCK or self.only[blocks[-1][0][3]] != self.only[cell[3]]:
                blocks.append([])
            blocks[-1].append(cell)
        return blocks

    def _in_order(self, registers):
        """Registers change one after the other, in their own places. So a register that takes
        the number of another one must come first. Returns groups of registers."""
        maker = {place: i for i, (place, _) in enumerate(registers)}
        after = [{maker[u] for u in self._uses(d) if u in maker and maker[u] != i}
                 for i, (_, d) in enumerate(registers)]     # these must come later
        before = [0] * len(after)
        for others in after:
            for i in others:
                before[i] += 1
        ready, order = [i for i, n in enumerate(before) if not n], []
        heapq.heapify(ready)
        while ready:
            i = heapq.heappop(ready)
            order.append(i)
            for other in after[i]:
                before[other] -= 1
                if not before[other]:
                    heapq.heappush(ready, other)
        groups = [order[i:i + REGISTERS] for i in range(0, len(order), REGISTERS)]
        # Some registers swap numbers in a circle. One group reads everything before it writes.
        circle = [i for i, n in enumerate(before) if n]
        groups += [circle] if circle else []
        return [[registers[i] for i in group] for group in groups]

    def _divide(self, count, busy):
        """Divide the work between threads. Returns (cells, memories, registers) for each.

        A thread has everything that its registers need, also if another one has the same
        cells or memories. So threads only tell each other which registers changed, once per
        tick. busy: how the names of registers begin that change a lot."""
        if count == 1:
            return [(self.cells, list(range(len(self.memories))), self.registers)]
        # Numbers of units from here on: a team always stays together.
        units = self._units([out for *_, out in self.cells], self.cell_team)
        registers = self._units([place for place, _ in self.registers], self.register_team)
        memories = self._units(range(len(self.memories)), self.memory_team)
        memory_unit = {m: n for n, unit in enumerate(memories) for m in unit}
        maker = {self.cells[i][3]: n for n, unit in enumerate(units) for i in unit}
        reads = [{memory_unit[self.cells[i][1]["memory"]] for i in unit if self.cells[i][0] == "read"} for unit in units]
        looks = [{u for i in unit for k, bits in self.cells[i][2].items() if k not in OUTPUTS for u in self._uses(bits)}
                 | self._uses([bit for bit, _ in self.only[self.cells[unit[0]][3]]]) for unit in units]
        needs = [{maker[u] for u in look if u in maker} for look in looks]
        write_looks = [{u for m in unit for w in self.memories[m]["writes"] for bits in w for u in self._uses(bits)}
                       for unit in memories]
        written = [{maker[u] for u in look if u in maker} for look in write_looks]
        register_looks = [{u for i in unit for u in self._uses(self.registers[i][1])} for unit in registers]

        def all_for(places, memories=()):
            """The numbers of all cells for these places. A memory is -1 - its number."""
            found, stack = set(), [maker[u] for u in places if u in maker] + [-1 - m for m in memories]
            while stack:
                one = stack.pop()
                if one not in found:
                    found.add(one)
                    stack += written[-1 - one] if one < 0 else needs[one]
                    if one >= 0:
                        stack += [-1 - m for m in reads[one]]
            return found
        often = {self.home[b][0] for name, bits in self.names.items() if name.startswith(busy)
                 for b in bits if not isinstance(b, str) and b in self.home}
        jobs = [all_for(look) for look in register_looks]
        busy_one = [any(self.registers[i][0] in often for i in unit) for unit in registers]
        weight = [0.1 * self.unit_work(len(unit)) for unit in units]
        for cells, x in zip(jobs, busy_one):
            if x:
                for cell in cells:
                    if cell >= 0:
                        weight[cell] = self.unit_work(len(units[cell]))

        # What each register needs: cells and memories, and other registers. The second one must
        # be sent if it lives in another thread. The host asks the first thread, so everything
        # that the host can see stays there.
        owner = {self.registers[i][0]: n for n, unit in enumerate(registers) for i in unit}

        def sources(cells, places):
            for one in cells:
                places |= looks[one] if one >= 0 else write_looks[-1 - one]
            return {owner[u] for u in places if u in owner}
        asked = {u for bits in self.outputs.values() for u in self._uses(bits)}
        visible = all_for(asked)
        needed = [sources(cells, set(look)) for cells, look in zip(jobs, register_looks)]
        first = sources(visible, set(asked))
        price = [(SEND if x else SEND / 10) * len(unit) for x, unit in zip(busy_one, registers)]

        # Begin with registers that are close to each other, then move them one by one.
        order, known = [], set()
        for root in range(len(jobs)):
            queue = [root]
            while queue:
                i = queue.pop()
                if i not in known:
                    known.add(i)
                    order.append(i)
                    queue += sorted(needed[i] - known, reverse=True)
        alone = [sum(weight[c] for c in cells if c >= 0) for cells in jobs]
        total, home, done = sum(alone), [0] * len(jobs), 0
        for i in order:
            home[i] = 0 if i in first else min(count - 1, int(count * done / total))
            done += alone[i]
        uses = [{} for _ in range(count)]          # how many registers of a thread need this cell
        wants = [{} for _ in range(count)]         # ... or this register
        work = [0.0] * count

        def change(i, t, by):
            """Register i comes to thread t (by = 1) or leaves it (-1)."""
            for one in jobs[i]:
                uses[t][one] = uses[t].get(one, 0) + by
                if uses[t][one] == (by + 1) // 2:
                    work[t] += by * (weight[one] if one >= 0 else 1)
            for r in needed[i]:
                wants[t][r] = wants[t].get(r, 0) + by

        def talk(i, t):
            """What it costs to get what register i needs, if it is in thread t (and not there yet),
            and to send register i to the others."""
            get = sum(price[r] for r in needed[i] if home[r] != t and r != i and not wants[t].get(r))
            return get + sum(price[i] for o in range(count) if o != t and wants[o].get(i))
        for one in visible:
            uses[0][one] = 1
            work[0] += weight[one] if one >= 0 else 1
        for r in first:
            wants[0][r] = 1
        for i, t in enumerate(home):
            change(i, t, 1)
        for turn in range(12):
            moved, limit = 0, 1.04 * sum(work) / count
            for i in order:
                if i in first:
                    continue
                now = home[i]
                change(i, now, -1)
                best = None
                for t in range(count):
                    more = sum(weight[c] if c >= 0 else 1 for c in jobs[i] if not uses[t].get(c))
                    price_now = more + talk(i, t) + 3 * max(0, work[t] + more - limit)
                    if best is None or price_now < best[0] - 1e-9 or (t == now and price_now <= best[0] + 1e-9):
                        best = price_now, t
                home[i] = best[1]
                change(i, home[i], 1)
                moved += home[i] != now
            if not moved:
                break
        parts = [{one for one, n in used.items() if n > 0} for used in uses]
        mine = [[i for i, t in enumerate(home) if t == me] for me in range(count)]
        for m in range(len(memories)):              # memories that only the host reads
            if not any(-1 - m in part for part in parts):
                parts[0] |= all_for((), [m])
        return [([self.cells[i] for c in sorted(part) if c >= 0 for i in units[c]],
                 sorted(m for unit in part if unit < 0 for m in memories[-1 - unit]),
                 [self.registers[i] for n in sorted(own) for i in registers[n]]) for part, own in zip(parts, mine)]

    def unit_work(self, size):
        """How much work a team of this size is, compared with one cell."""
        return 1

    # Other tools can add C# here, for example to count: when a place gets a new number, when a
    # memory is written, and once per tick, when all cells are ready.
    def at_change(self, place, new):
        return ""

    def at_write(self, memory):
        return ""

    def at_ready(self):
        return ""

    def _part(self, me, cells, memories, registers, elsewhere):
        """C# for the work of one thread. elsewhere: place -> which other threads need it."""
        blocks = self._blocks(cells)
        groups = self._in_order(registers)
        # Three kinds of blocks, each with flag words of their own: cells, memories, registers.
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
            return "".join(f"w[{k}]|=0x{m:x}UL;" for k, m in masks(wake))
        readers = [set() for _ in self.words]      # which blocks look at each place
        memory_readers = {m: set() for m in memories}
        for b, block in enumerate(blocks):
            for u in self._uses([bit for bit, _ in self.only[block[0][3]]]):
                readers[u].add(b)
            for kind, p, c, out in block:
                if kind == "read":
                    memory_readers[p["memory"]].add(b)
                for k, bits in c.items():
                    if k not in OUTPUTS:
                        for u in self._uses(bits):
                            readers[u].add(b)
        for g, group in enumerate(groups):
            for _, d in group:
                for u in self._uses(d):
                    readers[u].add(first_group + g)
        for i, m in enumerate(memories):
            for write in self.memories[m]["writes"]:
                for bits in write:
                    for u in self._uses(bits):
                        readers[u].add(first_write + i)
        seen = {u for bits in self.outputs.values() for u in self._uses(bits)}

        def store(results):
            """Save the numbers (place, C#, readers) of a block, and wake the blocks that look at
            those that changed. Those with the same readers share one question "did it change?"."""
            together = {}
            for place, text, wake in results:
                together.setdefault(tuple(sorted(wake)), []).append((place, text))
            text = ""
            for wake, numbers in together.items():
                saves = "".join(f"{self.at_change(p, t)}s[{p}]={t};" for p, t in numbers)
                words = masks(wake)
                if not wake:
                    text += saves
                    continue
                text += "d=" + "|".join(f"({t}^s[{p}])" for p, t in numbers) + ";"
                if len(words) == 1:            # without a jump, that the processor could guess wrong
                    text += saves + "d=(ulong)((long)(d|(0UL-d))>>63);"
                    text += "".join(f"w[{k}]|=d&0x{m:x}UL;" for k, m in words)
                else:
                    text += f"if(d!=0){{{saves}{marks(wake)}}}"
            return text + "\n"

        lines = []
        for b, block in enumerate(blocks):
            lines.append(f"void B{b}(ulong*s,ulong*w){{ulong d;")
            rests = "||".join(f"{self.value([bit])}{'==' if yes else '!='}0" for bit, yes in self.only[block[0][3]])
            lines.append(f"if({rests})return;" if rests else "")
            local, results = set(), []
            for kind, p, c, out in block:
                lines.append(f"ulong t{out}={self.cell(kind, p, c, local)};")
                local.add(out)
                others = readers[out] - {b}
                if others or out in seen:
                    results.append((out, f"t{out}", others))
            lines.append(store(results) + "}")
        for i, m in enumerate(memories):
            memory = self.memories[m]
            lines.append(f"void B{first_write + i}(ulong*s,ulong*w){{ulong n,e,a;")
            kind = holder(memory["width"])
            for enable, at, data in memory["writes"]:
                limit = f"&&a<{memory['size']}" if memory["size"] < memory["span"] else ""
                lines.append(f"e={self.value(enable)};if(e!=0){{a={self.value(at)};if(a<{memory['span']}UL{limit})"
                             f"{{n=(m{m}[a]&~e)|({self.value(data)}&e);{self.at_write(m)}"
                             f"if(n!=m{m}[a]){{m{m}[a]=({kind})n;{marks(memory_readers[m])}}}}}}}")
            lines.append("}")
        for g, group in enumerate(groups):
            lines.append(f"void B{first_group + g}(ulong*s,ulong*w){{ulong d;")
            lines += [f"ulong t{place}={self.value(d)};" for place, d in group]
            lines += [f"if(t{place}!=s[{place}]){{"
                      + "".join(f"Out{t}[0]={place};Out{t}[1]=t{place};Out{t}+=2;" for t in elsewhere[place]) + "}"
                      for place, _ in group if elsewhere.get(place)]
            lines.append(store([(place, f"t{place}", readers[place]) for place, _ in group]) + "}")

        def loop(k, once):
            """Run the blocks of flag word k, the lowest one first. Cells can wake others in this
            tick, but memories and registers only wake blocks for the next one."""
            cases = "".join(f"case {b % 64}:B{b}(s,w);break;" for b in everything if b // 64 == k)
            go = f"y=x&(0UL-x);x^=y;{'' if once else f'w[{k}]=x;'}switch(Index[(y*0x03f79d71b4cb0a89UL)>>58]){{{cases}}}"
            return f"x=w[{k}];w[{k}]=0;while(x!=0){{{go}}}\n" if once else f"while((x=w[{k}])!=0){{{go}}}\n"
        loops = [loop(k, k * 64 >= first_write) for k in range(flag_words)]
        cells_run = "".join(loops[:first_write // 64])
        kinds = {m: holder(self.memories[m]["width"]) for m in memories}
        make = "".join(f"m{m}=({kind}*)Chip.New({self.memories[m]['size']},sizeof({kind}));"
                       + "".join(f"m{m}[{k}]={v};" for k, v in enumerate(self.memories[m]["start"])
                                 if v and len(self.memories[m]["start"]) <= 64) for m, kind in kinds.items())
        begin = "".join(f"S[{p}]={v}UL;" for p, v in self.start.items())
        # What to wake when a number arrives from another thread: for each place where its
        # list begins. A list is: how many, then flag words and what to switch on in them.
        lists, begins = [0], [0] * len(self.words)
        others = [p[0] for p in self.inputs.values()] + [p for p, who in elsewhere.items() if me in who]
        for place in others:
            begins[place] = len(lists)
            found = masks(readers[place])
            lists += [len(found), *(x for pair in found for x in pair)]
        return f"""unsafe sealed class Part{me}{{
public ulong*S,W;readonly int*Index;{"".join(f"public {kind}*m{m};" for m, kind in kinds.items())}
{"".join(f"public ulong*Out{t};" for t in range(8))}
readonly ulong*Lists;readonly int*Begins;
static readonly ulong[] AllLists={{{",".join(f"{x}UL" for x in lists)}}};
static readonly int[] AllBegins={{{",".join(map(str, begins))}}};
public Part{me}(){{S=(ulong*)Chip.New({len(self.words)},8);W=(ulong*)Chip.New({flag_words + 1},8);
Index=(int*)Chip.New(64,4);for(int i=0;i<64;i++)Index[((1UL<<i)*0x03f79d71b4cb0a89UL)>>58]=i;
Lists=(ulong*)Chip.New(AllLists.Length,8);for(int i=0;i<AllLists.Length;i++)Lists[i]=AllLists[i];
Begins=(int*)Chip.New(AllBegins.Length,4);for(int i=0;i<AllBegins.Length;i++)Begins[i]=AllBegins[i];
{make}{begin}Wake();}}
public void Wake(){{ulong*w=W;{marks(everything)}}}
public void Put(int place,ulong value){{if(S[place]==value)return;S[place]=value;ulong*l=Lists+Begins[place];
for(int n=(int)*l++;n>0;n--,l+=2)W[l[0]]|=l[1];}}
// Numbers from another thread: how many, then places and numbers.
public void Take(ulong*box){{ulong n=box[0];for(box++;n>0;n--,box+=2)Put((int)box[0],box[1]);}}
public void Cells(){{ulong*s=S,w=W;int*Index=this.Index;ulong x,y;
{cells_run}}}
public void Tick(){{ulong*s=S,w=W;int*Index=this.Index;ulong x,y;
{cells_run}{self.at_ready()}{"".join(loops[first_write // 64:])}}}
{chr(10).join(lines)}
}}
"""

    def source(self, threads=1, busy=""):
        parts = self._divide(threads, busy)
        elsewhere = {}                     # register -> the other threads that need it
        for t, (cells, memories, registers) in enumerate(parts):
            needed = {u for _, _, c, _ in cells for k, bits in c.items() if k not in OUTPUTS for u in self._uses(bits)}
            needed |= {u for _, _, _, out in cells for u in self._uses([bit for bit, _ in self.only[out]])}
            needed |= {u for _, d in registers for u in self._uses(d)}
            needed |= {u for m in memories for w in self.memories[m]["writes"] for bits in w for u in self._uses(bits)}
            own = {place for place, _ in registers}
            for place, _ in self.registers:
                if place in needed and place not in own:
                    elsewhere.setdefault(place, []).append(t)
        texts = [self._part(t, *part, elsewhere) for t, part in enumerate(parts)]
        self.part = 0                      # the host looks at the numbers of the first thread
        others = range(1, threads)
        ordered = [(a, b) for a in range(threads) for b in range(threads) if a != b]

        def put(place):
            sends = "".join(f"P0.Out{t}[0]={place};P0.Out{t}[1]=value;P0.Out{t}+=2;" for t in others)
            return f"{{ulong*s=P0.S;if({self.look(place)}!=value){{P0.Put({place},value);{sends}}}}}"
        inputs = "".join(f'if(name=="{n}"){{{put(p[0])}return;}}' for n, p in self.inputs.items())
        inputs += 'throw new ArgumentException(name);'
        outputs = "".join(f'if(name=="{n}")return {self.value(b)};' for n, b in self.outputs.items()
                          if len(b) <= 64)      # wider ones only matter inside the design
        # The same again, one method each: Set_name and Get_name. These are much faster.
        quick = "".join(f"public void Set_{n}(ulong value){{{put(p[0])}}}\n" for n, p in self.inputs.items())
        quick += "".join(f"public ulong Get_{n.replace('.', '_')}(){{ulong*s=P0.S;return {self.value(b)};}}\n"
                         for n, b in self.outputs.items() if len(b) <= 64)
        names = "".join(f'Memories["{m["name"]}"]={i};Sizes[{i}]={m["size"]};' for i, m in enumerate(self.memories))
        owners = [[t for t, part in enumerate(parts) if i in part[1]] for i in range(len(self.memories))]
        peek = "".join(f"case {i}:return P{who[0]}.{self.peek(i, 'at')};" for i, who in enumerate(owners))
        poke = "".join(f"case {i}:" + "".join(f"P{t}.{self.peek(i, 'at')}=({holder(m['width'])})value;" for t in who) + "break;"
                       for i, (m, who) in enumerate(zip(self.memories, owners)))
        # Every thread has two boxes for every other one, for even and odd ticks. Ready[8*t] is
        # the tick that thread t is ready for. It has filled its boxes for that one.
        room = 2 * (len(self.registers) + 64) + 8
        boxes = "".join(f"static readonly ulong*X{a}{b}=(ulong*)New({2 * room},8);" for a, b in ordered)

        def tick(me):
            """One tick for one thread, when it knows that the tick before is complete."""
            rest = [t for t in range(threads) if t != me]
            return ("".join(f"if(Volatile.Read(ref Ready[{8 * t}])<n)Wait({t},n);" for t in rest)
                    + "".join(f"P{me}.Take(X{t}{me}+(n-1&1)*{room});" for t in rest)
                    + "".join(f"P{me}.Out{t}=X{me}{t}+(n&1)*{room}+1;" for t in rest) + f"P{me}.Tick();")

        def close(me):
            """Write how many numbers are in the boxes of tick n."""
            return "".join(f"X{me}{t}[(n&1)*{room}]=(ulong)(P{me}.Out{t}-(X{me}{t}+(n&1)*{room}+1))/2;"
                           for t in range(threads) if t != me)
        workers = "".join(f"void Work{t}(){{for(long n=1;;n++){{{tick(t)}{close(t)}Volatile.Write(ref Ready[{8 * t}],n+1);}}}}\n"
                          for t in others)
        start = "".join(f"P0.Out{t}=X0{t}+1;Ready[{8 * t}]=1;" for t in others)
        start += "".join(f"{{var t=new Thread(Work{t});t.IsBackground=true;t.Start();}}" for t in others)
        settle = "".join(f"if(Volatile.Read(ref Ready[{8 * t}])<=Ticks)Wait({t},Ticks+1);" for t in others)
        if threads == 1:
            main = "P0.Tick();Ticks++;"
        else:
            main = f"long n=Ticks;{close(0)}n++;Volatile.Write(ref Ready[0],n);{tick(0)}Ticks=n;"
        before = "".join(f"ulong b{i}=Get_{n.replace('.', '_')}();" for i, n in enumerate(self.stops))
        same = "".join(f"&&Get_{n.replace('.', '_')}()==b{i}" for i, n in enumerate(self.stops))
        go = self._go(threads) or f"{before}int n=0;do{{Tick();n++;}}while(n<most{same});return n;"
        return f"""// Made by hardware/turbo.py
using System;using System.Collections.Generic;using System.Runtime.InteropServices;using System.Threading;
public unsafe sealed class Chip{{
{"".join(f"readonly Part{t} P{t}=new Part{t}();" for t in range(threads))}
public Dictionary<string,int> Memories=new Dictionary<string,int>();
public int[] Sizes=new int[{len(self.memories)}];
public long Ticks;
readonly long*Ready=(long*)New({8 * threads},8);
{boxes}
public static byte*New(int n,int size){{byte*p=(byte*)Marshal.AllocHGlobal(n*size+192);p+=64-((long)p&63);for(int i=0;i<n*size;i++)p[i]=0;return p;}}
public static ulong Odd(ulong x){{ulong r=0;while(x!=0){{r^=1;x&=x-1;}}return r;}}
public Chip(){{{names}{start}}}
// Other threads need less than a millionth of a second. If it takes long, let others work.
void Wait(int t,long n){{int i=0;while(Volatile.Read(ref Ready[8*t])<n){{if(++i<50000)Thread.SpinWait(1);else Thread.Sleep(i<50100?0:1);}}}}
{workers}void Settle(){{{settle}}}
public void Wake(){{Settle();{"".join(f"P{t}.Wake();" for t in range(threads))}}}
public void Set(string name,ulong value){{{inputs}}}
{quick}public ulong Get(string name){{ulong*s=P0.S;{outputs}throw new ArgumentException(name);}}
// The outputs as they are right now. Get() is faster, but only right for registers.
public ulong Now(string name){{Settle();{"".join(f"P0.Take(X{t}0+(Ticks&1)*{room});" for t in others)}P0.Cells();return Get(name);}}
// Look into a memory, or change it. After changing: Wake().
public ulong Peek(int memory,int at){{Settle();switch(memory){{{peek}}}throw new ArgumentException();}}
public void Poke(int memory,int at,ulong value){{Settle();switch(memory){{{poke}}}}}
public void Tick(){{{main}}}
// Up to this many ticks. Stops early if an output changes that the host waits for. Returns how many it made.
public int Go(int most){{{go}}}
}}
{"".join(texts)}"""

    def _go(self, threads):
        """C# for a quicker way to make many ticks, if there is one."""
        return ""


def has_c():
    """Is there a C compiler for the faster way (hardware/turbo_c.py)?"""
    from hardware.turbo_c import COMPILER as compiler
    return compiler.exists()


def threads_here():
    """A good number of threads for this computer, if it has nothing else to do. The faster way
    needs so little time for a tick that telling the others would take as long as the work."""
    if has_c():
        return 1
    return 3 if (os.cpu_count() or 1) >= 6 else 2 if (os.cpu_count() or 1) >= 4 else 1


def build(files, top, host, name, watch=(), settings=None, threads=1, busy="",
          use_c=None, stops=()):
    """Turn Verilog files and a C# host program into a fast simulator. Returns its path.

    watch: names of wires in the design that the host reads, with chip.Get("a.b") or, much
    faster, chip.Get_a_b().
    settings: parameters of the top module, whole numbers only.
    threads: how many share the work. busy: how the names of the busiest registers begin.
    stops: outputs or watched wires. chip.Go(n) makes n ticks, or fewer if one of these changes.
    use_c: True or False for the way with or without a C compiler. None: the best one there is."""
    from hardware import turbo_c
    use_c = has_c() if use_c is None else use_c
    folder = BUILD / "turbo"
    folder.mkdir(parents=True, exist_ok=True)
    fingerprint = hashlib.sha256()
    for path in [Path(__file__), Path(turbo_c.__file__), Path(host), *map(Path, files)]:
        fingerprint.update(path.read_bytes())
    fingerprint.update(repr((top, watch, settings, threads, busy, use_c, stops)).encode())
    # The files that $readmemh reads also count, so the host loads them itself.
    program = folder / f"{name}_{fingerprint.hexdigest()[:12]}.exe"
    library = program.with_suffix(".dll")
    if program.exists() and (library.exists() or not use_c):
        return program
    for old in [*folder.glob(f"{name}_*.exe"), *folder.glob(f"{name}_*.dll"), *folder.glob(f"{name}_*.exe.config")]:
        # "graphics_8" must not delete what belongs to "graphics_8_light".
        if len(old.name.split(".")[0]) == len(program.stem):
            try:
                old.unlink()
            except OSError:
                pass  # still running
    # Each build works in its own folder, so several can run at the same time.
    with tempfile.TemporaryDirectory(dir=folder) as own:
        netlist, source, fresh = (Path(own) / f"{name}.{end}" for end in ("json", "cs", "exe"))
        listed = " ".join(Path(f).resolve().relative_to(PROJECT).as_posix() for f in files)
        chosen = "".join(f"chparam -set {k} 32'sd{v & 0xFFFFFFFF} {top}; " for k, v in (settings or {}).items())
        run_tool("yosys", "-q", "-p", f"read_verilog {listed}; {chosen}hierarchy -check -top {top}; proc; flatten; "
                 "opt; wreduce; peepopt; opt_clean; dffunmap; memory_collect; opt_clean; "
                 f"write_json {netlist.relative_to(PROJECT).as_posix()}")
        module = json.loads(netlist.read_text())["modules"][top]
        for wire in watch:  # make inner wires visible as if they were outputs
            module["ports"][wire] = {"direction": "output", "bits": module["netnames"][wire]["bits"]}
        ready = [(Path(f"{fresh}.config"), Path(f"{program}.config")), (fresh, program)]
        design = turbo_c.Teams(module) if use_c else Design(module)
        design.stops = stops
        if use_c:
            source.write_text(design.source(threads, busy, library.name))
            code = Path(own) / f"{name}.c"
            code.write_text(design.program())
            turbo_c.compile_c(code, code.with_suffix(".dll"))
            ready.insert(0, (code.with_suffix(".dll"), library))      # the program needs it
        else:
            source.write_text(design.source(threads, busy))
        compile_csharp([source, host], fresh)
        for new, final in ready:
            try:
                os.replace(new, final)
            except OSError:
                if not final.exists():  # otherwise another build was first, and it is the same
                    raise
    return program


def compile_csharp(sources, program):
    if not COMPILER.exists():
        raise FileNotFoundError("Turbo needs Windows with .NET Framework 4")
    temporary = str(PROJECT / ".tmp")
    result = subprocess.run([str(COMPILER), "-nologo", "-unsafe", "-optimize+", "-platform:x64", "-warn:0",
                             "-r:System.Windows.Forms.dll", "-r:System.Drawing.dll",
                             f"-out:{program}", *map(str, sources)], capture_output=True, text=True,
                            env=dict(os.environ, TEMP=temporary, TMP=temporary), cwd=PROJECT)
    if result.returncode:
        raise RuntimeError(f"the C# compiler failed:\n{result.stdout[-3000:]}")
    Path(f"{program}.config").write_text(OLDER)
