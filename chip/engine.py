"""The fast AI engine of Sillu Neo, simulated one clock tick at a time.

It has 16 multipliers, like the 4x4 grid of Sillu-T1, but works differently. The weights have
their own memory, cut into four banks that can each read another place on the same tick. Each
bank has a lane:

    lane 0 does the inputs 0, 4, 8...   lane 1 the inputs 1, 5, 9...   and so on

On each tick a lane takes its next input that is not 0, and its bank gives the 4 weights
that belong to it, one for each of 4 answers. So nothing is multiplied by 0, and a lane
that meets many zeros runs ahead of the others. The inputs and answers are in a second
memory, so the next 16 inputs can arrive while the lanes multiply.

A program has few commands, because LOOK does a whole window for many answers:

    SET, ADD, LOOP, STOP    like on Sillu-T1
    SHIFT v                 wait until all is saved, then set how much LOOK shrinks answers
    LOOK rows, count, answers    see "count" inputs in each of so many rows. The first is
                            at r1, and each row starts r4 further. The weights are at r2
                            (in their own memory), the answers go to r3, and r3 moves on. The answers are shrunk
                            to 0..127 (1 byte each)
    SCORE rows, count, answers   the same, but the answers stay whole (4 bytes each)

While LOOK works, the commands after it are already read. So a LOOK may only read what was
saved before the last SHIFT. The weights are stored in groups of 4 answers: 4 biases of 32
bits, then 4 weights for each input.

Weights can also be stored in half the space (see half.py). A layer then has a list of 16
weights, and each weight is only 4 bits, which say which one of the list it is:

    TABLE r2                wait until all is saved, then read the 16 weights at r2, which moves on
    LOOK 1, 64, 4, half     the same as LOOK, for weights of 4 bits. SCORE can do it too

A row of a bank then has the weights of two inputs. At its full size the engine only switches on
the half of the bank that it needs.

A model that does not fit in the weights memory can stay in the big RAM (see ram.py):

    FETCH count             copy so many pieces of 128 bytes from the RAM to the weights memory at r7.
                            r0 says which piece is the first, and moves on

FETCH does not wait for the RAM: the next commands go on. So the weights memory is used as two
halves. While LOOK works with the weights in one half, the next ones arrive in the other. A LOOK or
TABLE only waits if its own half is still being filled, and a FETCH waits for the FETCH before
it, and until no LOOK needs its half any more.

At its full size there is another command, for layers that see all their inputs at once. It
only brings the weights of inputs that are not 0 from the RAM (see flow.py):

    FLOW size, count, answers, half   "count" inputs from r1, and answers of "size" bytes, 1 or 4, to
                            r3. The first piece of the RAM is r0. It waits until all is done and saved

At its full size it works on 16 answers at the same time instead of 4 ("together"). It has 64 multipliers
and reads 64 bytes of weights per tick. Everything else is the same. Only saving 16 whole
answers takes 4 ticks, so the next group may finish 4 ticks later at the earliest.

For language models it has a helper there, for all that is not multiplying by weights. Its commands,
SCALE and VEC, are in helper.py. LOOK and SCORE can look back at a story: register r5 says which word
it is now, from 0, and these words can follow the command:

    some_answers            only as many groups of answers as there are words. r3 moves on as usual
    some_inputs             only as many inputs as there are words

At its full size it can also have four teams, each with 64 multipliers: 256 in all. All teams do the
same command on the same tick, but each for its own story or picture. So the weights are brought
once and used four times. Each team has its own memory for inputs and answers, its own helper
and its own story notebook (a weights memory, used by LOOKs with some_answers or some_inputs). An input
is only skipped if it is 0 for all teams that work. The memories lie one behind the other: team 1
starts at address memory_bytes, and so on.
"""
import numpy as np

from . import helper
from .chip import Report
from .flow import BLOCK, Flow, flow_bytes
from .half import VALUES, pack
from .machine import INT32, Machine
from .ram import PIECE, Wires

N = 4
SLOTS = 4                      # each slot keeps 16 inputs close to the multipliers
CODES = {"STOP": 0, "SET": 1, "ADD": 2, "LOOP": 7, "SCALE": 8, "SHIFT": 9, "TABLE": 10, "FETCH": 11, "FLOW": 12, "SCORE": 13, "VEC": 14, "LOOK": 15}
NAMES = {code: name for name, code in CODES.items()}
WORDS = {"half": 1, "some_answers": 2, "some_inputs": 4, "first": 2, "ratio": 4, "fitting": 8}     # bits 13 to 16


def encode(name, *numbers, together=N):
    """4 bits: which command | 4 bits: a register, or rows | 24 bits: a value. For LOOK and
    SCORE the value is: 8 bits groups of answers ("together" in each) | 2 bits 0 | "half" | "keep" | 12 bits words in a row."""
    register = value = 0
    if name in ("LOOK", "SCORE"):
        register, count, answers, *half = numbers
        if (not (1 <= register <= 15 and 4 <= count < 16384 and together <= answers <= 255 * together)
                or count % N or answers % together
                or half not in ([], [1], [2], [4]) or half in ([2], [4]) and (together != 16 or register != 1)):
            raise ValueError(f"{name} {register}, {count}, {answers} is not possible")
        # A small window fits in the slots, so it is read only once for all groups.
        keep = register * -(-count // 16) <= SLOTS
        value = answers // together << 16 | sum(half) << 13 | keep << 12 | count // N
    elif name == "FLOW":
        register, count, answers, *half = numbers
        if (register not in (1, 4) or not 4 <= count < 16384 or count % N or together != 16
                or not BLOCK <= answers <= 255 * BLOCK or answers % BLOCK or half not in ([], [1])):
            raise ValueError(f"FLOW {register}, {count}, {answers} is not possible")
        value = answers // BLOCK << 16 | len(half) << 13 | count // N
    elif name == "SCALE":
        m, s = numbers
        if not (0 <= m <= 2**16 and 0 <= s < 48) or together != 16:
            raise ValueError(f"SCALE {m}, {s} is not possible")
        value = s << 17 | m
    elif name == "VEC":
        register, count, *flags = numbers
        if (not 0 <= register < len(helper.JOBS) or not 4 <= count < 16384 or count % N or together != 16
                or register in (helper.JOBS["KEY"], helper.JOBS["VALUE"]) and count % 16 or len(flags) > 1):
            raise ValueError(f"VEC {register}, {count} is not possible")
        value = sum(flags) << 13 | count // N
    elif name == "SHIFT":
        value, = numbers
        if not 0 <= value < 32:
            raise ValueError("SHIFT must be from 0 to 31")
    elif name == "TABLE":
        register, = numbers
        if register != 2:
            raise ValueError("TABLE reads at r2")
    elif name == "FETCH":
        value, = numbers
        if not 0 < value < 2**23:
            raise ValueError("FETCH needs at least one piece")
    elif name != "STOP":
        register, value = numbers
        if not (0 <= register < 8 and -(2**23) <= value < 2**23):
            raise ValueError(f"{name} r{register}, {value} is not possible")
    return CODES[name] << 28 | register << 24 | value & 0xFFFFFF


def assemble(text, together=N):
    """Program text -> 32-bit numbers. Labels end with ":"."""
    labels, lines = WORDS | helper.JOBS, []
    for line in text.splitlines():
        line = line.split("#")[0].strip()
        if line.endswith(":"):
            labels[line[:-1]] = len(lines)
        elif line:
            lines.append(line)
    words = []
    for line in lines:
        name, _, rest = line.partition(" ")
        parts = [p.strip() for p in rest.split(",")] if rest else []
        if name not in CODES:
            raise ValueError(f"unknown command {name}")
        words.append(encode(name, *(labels[p] if p in labels else int(p.removeprefix("r")) for p in parts),
                            together=together))
    return words


class Engine:
    """Works like chip.Machine, but runs programs for the fast engine."""

    write, read, _check = Machine.write, Machine.read, Machine._check

    def __init__(self, memory_bytes, weights, together=N, ram=None, teams=1):
        """memory_bytes: for inputs and answers. weights: all bytes of the other memory.
        together: 4 or 16 answers at the same time. ram: a Ram, for FETCH. teams: 1 or 4. Then weights
        are the bytes of all teams, and "working" says how many of them do something."""
        if teams not in (1, 4) or teams == 4 and (together != 16 or len(weights) % teams):
            raise ValueError("there can be 1 team, or 4 with 64 multipliers each")
        if memory_bytes % 16 or len(weights) % (4 * together) or together not in (4, 16):
            raise ValueError("both memories need a multiple of 16 bytes (or 64 bytes of weights)")
        self.together = together
        self.teams = self.working = teams
        self.data = np.zeros(teams * memory_bytes, dtype=np.uint8)
        self.weights, self.ram = weights, ram
        self.size, self.weight_bytes = memory_bytes, len(weights) // teams      # of one team

    def _weights(self, place, dtype, own=False):
        """4 (or 16) numbers from the weights memory. own: each team reads its own notebook."""
        size = self.together * np.dtype(dtype).itemsize
        if place < 0 or place + size > self.weight_bytes:
            raise ValueError(f"address {place} is outside the weights memory")
        if own and self.working > 1:
            return np.stack([self.weights[start:start + size].view(dtype) for start in
                             range(place, self.working * self.weight_bytes, self.weight_bytes)]).astype(np.int64)
        return self.weights[place:place + size].view(dtype).astype(np.int64)

    def _read_all(self, place, count):
        """Bytes from the memory of each working team, a row for each."""
        self._inside(place, count)
        return np.stack([self.read(t * self.size + place, (count,), np.int8) for t in range(self.working)])

    def _write_all(self, place, numbers):
        self._inside(place, numbers[0].nbytes)
        for t, row in enumerate(numbers):
            self.write(t * self.size + place, row)

    def _inside(self, place, size):
        if place < 0 or place + size > self.size:
            raise ValueError(f"address {place} is outside the memory of a team")

    def run(self, program, max_ticks=10_000_000):
        """Run until STOP and return a Report. It does on each tick what the circuits do."""
        V, T = self.together, self.working
        quiet = 0                           # until then, saving 16 whole answers goes on
        registers = [0] * 8
        line = shift = commands = loaded = saved = multiplications = decoded = 0
        unsafe = np.zeros(self.size + 16, dtype=bool)       # answers since the last SHIFT
        loader = pending = now = None       # LOOKs: reading inputs, waiting, multiplying
        slots = [None] * SLOTS              # [window, inputs left for each lane, all inputs]
        window_in = window_now = 0          # numbers of the windows being read and multiplied
        sizes = {}                          # window -> words in it, once it is read
        arriving = None                     # a slot that memory is filling on this tick
        fresh = False
        saving = [None] * 5                 # answers on their way to memory
        totals = None
        table = np.zeros(VALUES, dtype=np.int64)
        wires = self.ram and Wires(self.ram, 4 * V)
        middle = self.weight_bytes // 2     # of the weights memory
        asking = to_come = ask_at = put_at = outside = 0       # for FETCH: rows
        filling = None                      # which half is being filled
        flow = None
        scale, stories = (0, 0), [helper.Helper(self, t) for t in range(T)]
        helping = 0                         # until then the helper works

        def half_of(place, size):
            if filling is not None and place // middle != (place + size - 1) // middle:
                raise ValueError("something lies in both halves of the weights memory")
            return place // middle


        for tick in range(1, max_ticks):
            # The pipeline moves. What a group saves arrives in memory 4 ticks later.
            if saving[0] is not None:
                place, numbers = saving[0]
                self._write_all(place, numbers)
                saved += numbers.nbytes
            saving = [*saving[1:], None]

            was_loader, was_pending, was_window = loader, pending, window_now
            # A slot that memory is filling now is not free.
            free = [i for i, s in enumerate(slots) if s is None and (arriving is None or i != arriving[0])]
            idle = tick > helping and flow is None and loader is None and pending is None and now is None and not any(s is not None for s in saving) and tick > quiet

            # 1. The command reader.
            name, r, value = NAMES.get(program[line] >> 28), program[line] >> 24 & 15, program[line] & 0xFFFFFF
            value -= (value >> 23) << 24
            taken = new_fetch = new_flow = None
            wait = (name in ("SHIFT", "TABLE", "STOP", "FLOW", "VEC") and not idle
                    or name in ("LOOK", "SCORE", "FETCH") and (flow is not None or tick <= helping)
                    or name in ("LOOK", "SCORE") and (was_loader is not None or was_pending is not None))
            if to_come:
                wait |= name in ("STOP", "FETCH", "FLOW", "VEC") or name in ("LOOK", "SCORE", "TABLE") and registers[2] // middle == filling
            if name == "FETCH":
                wait |= any(look is not None and look["weights"] // middle == registers[7] // middle for look in (now, pending))
            if not wait:
                commands += 1
                line += 1
                if name == "STOP":
                    return Report(round((N * V) ** 0.5), tick - commands, 0, multiplications, loaded + sum(h.loaded for h in stories), saved + sum(h.saved for h in stories), commands,
                                  outside_bytes=outside, decoded_weights=decoded, vector_ops=sum(h.operations for h in stories))
                elif name == "SET":
                    registers[r] = value
                elif name == "ADD":
                    registers[r] += value
                elif name == "LOOP":
                    registers[r] -= 1
                    if registers[r] > 0:
                        line = value
                elif name == "SCALE":
                    scale = value & 0x1FFFF, value >> 17 & 63
                elif name == "VEC":
                    helping = tick + max(h.work(r, value & 0xFFFFFF, registers, scale) for h in stories)
                    unsafe[:] = False
                elif name == "SHIFT":
                    shift = value
                    unsafe[:] = False
                elif name == "FETCH":
                    if wires is None:
                        raise ValueError("FETCH needs a RAM")
                    if registers[7] % (4 * V):
                        raise ValueError("a place is not on a whole word")
                    filling = registers[7] // middle
                    half_of(registers[7], value * PIECE)
                    self._weights(registers[7] + value * PIECE - 4 * V, "<i4")
                    new_fetch = value * PIECE // (4 * V)
                    fetch_from, put_at = (registers[0] & 0xFFFFFF) * PIECE // (4 * V), registers[7]
                    registers[0] += value
                elif name == "FLOW":
                    if wires is None or V != 16:
                        raise ValueError("FLOW needs a RAM, and an engine for 16 answers")
                    if registers[1] % 16 or registers[3] % 16:
                        raise ValueError("a place is not on a whole row")
                    bits = value & 0xFFFFFF
                    new_flow = Flow((registers[0] & 0xFFFFFF) * PIECE // (4 * V), registers[1], registers[3], bits & 0xFFF,
                                    bits >> 16, r, bits >> 13 & 1, shift, table, self.weight_bytes // (4 * V), T)
                elif name == "TABLE":
                    half_of(registers[2], 4 * V)
                    if registers[2] % (4 * V):
                        raise ValueError("a place is not on a whole word")
                    self._weights(registers[2], "<i4")          # it reads a whole row
                    table = self.weights[registers[2]:registers[2] + VALUES].view(np.int8).astype(np.int64)
                    registers[2] += 4 * V
                    loaded += 4 * V
                elif name in ("LOOK", "SCORE"):
                    if registers[1] % 4 or registers[4] % 4 or registers[2] % (4 * V) or registers[3] % (16 if name == "SCORE" else V):
                        raise ValueError("a place is not on a whole word")
                    bits = value & 0xFFFFFF
                    taken = {"rows": r, "words": bits & 0xFFF, "keep": bits >> 12 & 1, "half": bits >> 13 & 1, "groups": bits >> 16, "stride": r * (bits & 0xFFF),
                             "from": registers[1], "step": registers[4], "weights": registers[2],
                             "to": registers[3], "size": 4 if name == "SCORE" else 1, "own": bits >> 14 & 3 != 0}
                    rows = r * taken["words"]
                    half_of(registers[2], taken["groups"] * 4 * V * (1 + (rows + taken["half"] >> taken["half"])))
                    if bits >> 14 & 1:
                        taken["groups"] = (registers[5] & 255) // 16 + 1
                    if bits >> 15 & 1:
                        taken["words"] = (registers[5] & 255) // 4 + 1
                    unsafe[max(registers[3], 0):registers[3] + V * taken["groups"] * taken["size"]] = True
                    registers[3] += V * (bits >> 16) * taken["size"]
                else:
                    raise ValueError(f"unknown command {program[line - 1]:#010x}")

            # 2. Is this group of answers finished? Then save it, and read the next biases.
            working = [s for s in slots if s is not None and s[0] == window_now]
            finished = (now is not None and not fresh and window_now in sizes and tick > quiet - 4
                        and (arriving is None or arriving[1][0] != window_now)
                        and not any(any(s[1]) for s in working))
            biases = False
            fresh = False
            if finished or now is None:
                if finished:
                    out = totals
                    if now["size"] == 1:    # round, shrink, and turn negatives into 0
                        out = np.clip(out + ((1 << shift) >> 1) >> shift, 0, 127).astype(np.int8)
                    elif out.min() < INT32.min or out.max() > INT32.max:
                        raise OverflowError("a total went past 32 bits")
                    if V == 16 and now["size"] == 4:
                        quiet = tick + 7
                    saving[4] = now["to"], out.astype(np.int8 if now["size"] == 1 else np.int32)
                    now = dict(now, to=now["to"] + V * now["size"], groups=now["groups"] - 1,
                               weights=now["weights"] + 4 * V * (1 + (now["stride"] + now["half"] >> now["half"])))
                    if not now["keep"] or not now["groups"]:
                        del sizes[window_now]
                        window_now += 1
                        slots = [None if s is not None and s[0] < window_now else s for s in slots]
                    else:                   # the same inputs again, for the next answers
                        for s in slots:
                            if s is not None and s[0] == window_now:
                                s[1] = [list(lane) for lane in s[2]]
                    if not now["groups"]:
                        now = None
                if now is None and was_pending is not None:
                    now, pending = was_pending, None
                if now is not None:
                    totals = np.broadcast_to(self._weights(now["weights"], "<i4"), (T, V))
                    loaded += 4 * V
                    biases = fresh = True

            # 3. Fetch up to 16 inputs, if there is a free slot.
            arrived, arriving = arriving, None
            if loader is not None and free and window_in - was_window <= 1:
                words = min(4, loader["words"] - loader["at"])
                place = loader["row"] + 4 * loader["at"]
                numbers = self._read_all(place, 4 * words)
                if unsafe[place:place + 4 * words].any():
                    raise ValueError("LOOK reads something that was saved after the last SHIFT")
                loaded += 4 * words * T
                used = numbers.any(axis=0).tolist()
                lanes = [[(loader["seen"] + w, numbers[:, 4 * w + q, None].astype(np.int64)) for w in range(words) if used[4 * w + q]]
                         for q in range(N)]
                arriving = free[0], [window_in, [list(lane) for lane in lanes], lanes, loader["keep"]]
                loader["at"] += words
                loader["seen"] += words
                if loader["at"] == loader["words"]:
                    loader["at"] = 0
                    loader["row"] += loader["step"]
                    loader["left"] -= 1
                    if not loader["left"]:
                        sizes[window_in] = loader["seen"]
                        window_in += 1
                        loader.update(row=loader["from"], left=loader["rows"], seen=0, windows=loader["windows"] - 1)
                        if not loader["windows"]:
                            loader = None

            # 4. Each lane multiplies one input by its weights.
            if not biases:
                for q in range(N):
                    for s in working:
                        if s[1][q]:
                            word, number = s[1][q].pop(0)
                            place = now["weights"] + 4 * V * (1 + (word >> now["half"])) + V * q
                            weights = self._weights(place, np.int8, now["own"])
                            if now["half"]:     # 4 bits each: first those of an even word, then an odd one
                                small = weights.reshape(-1, V).astype(np.uint8)[:, (word & 1) * V // 2:][:, :V // 2]
                                decoded += V
                                weights = table[np.stack([small & 15, small >> 4], axis=2).reshape(len(small), -1)]
                            totals = totals + number * weights
                            loaded += (V // 2 if now["half"] and V == 16 else V) * (T if now["own"] else 1)
                            multiplications += V * T
                            break
            # A slot is free again when nobody needs it any more.
            slots = [None if s is not None and not s[3] and not any(s[1]) else s for s in slots]
            if arrived is not None:
                slots[arrived[0]] = arrived[1] if arrived[1][3] or any(arrived[1][1]) else None

            # 5. The RAM: ask for the next row, and store the one that arrives.
            if flow:
                answer = flow.tick(self._read_all, wires)
                if answer:
                    saving[3] = answer
                    if flow.size == 4:
                        quiet = tick + 6
                if not flow.active:
                    loaded, saved, outside = loaded + flow.loaded, saved + flow.saved, outside + flow.outside
                    multiplications, decoded = multiplications + flow.multiplications, decoded + flow.decoded
                    flow = None
            elif wires:
                asked, row = wires.tick(ask_at if asking else None)
                if asked:
                    asking, ask_at = asking - 1, ask_at + 1
                if row is not None:
                    self.weights[put_at:put_at + 4 * V] = row
                    put_at, to_come = put_at + 4 * V, to_come - 1
                    loaded, saved, outside = loaded + 4 * V, saved + 4 * V, outside + 4 * V
                if new_fetch:
                    asking = to_come = new_fetch
                    ask_at = fetch_from

            flow = new_flow or flow
            if taken is not None:
                pending = taken
                loader = dict(taken, row=taken["from"], left=taken["rows"], at=0, seen=0,
                              windows=1 if taken["keep"] else taken["groups"])
        raise RuntimeError("the program did not stop")


def _up(value, step):
    return -(-value // step) * step


class FastModel:
    """A translated model, written again for the fast engine. The answers stay exactly the
    same. model: from compile_model(..., grid_size=4, one_at_a_time=True), or an ImageModel.
    together: 4, or 16 for Sillu Neo at its full size.
    ram: a Ram, if there is one. A model that needs more than weight_bytes is stored in it at
    ram_at, and the engine fetches its weights in pieces, always one ahead. At full size, layers
    that see all inputs at once fetch only what they need (smart).
    teams: 4 to work on four inputs at the same time. The program is the same."""

    batch, n = 1, N

    def __init__(self, model, together=N, weight_bytes=None, ram=None, ram_at=0, smart=True, teams=1):
        self.together = V = together
        self.teams = teams
        if model.batch != 1 or model.n != N:
            raise ValueError("the fast engine needs a 4x4 model for one input at a time")
        self.model, self.layers, self.shifts = model, model.layers, model.shifts
        self.output_scale, self.sizes = model.output_scale, model.sizes
        looks = []                          # (window, stride, size, depth) of each layer
        if hasattr(model, "windows"):
            self.windows = model.windows
            looks = list(model.windows)
        looks += [None] * (len(self.layers) - len(looks))

        # Results of the layers take turns at the two ends of one area of memory.
        # Missing answers of an image layer count as extra ones that are always 0.
        sizes, depths = list(self.sizes), [None] * len(looks)
        for i, look in enumerate(looks[:-1]):
            if look is not None:
                old = self.layers[i][0].shape[1]
                depths[i + 1] = old, _up(old, V)
                sizes[i + 1] = sizes[i + 1] // old * _up(old, V)
        # A FLOW always makes 64 answers at once, so for a few answers it would fetch too much.
        self.flows = [smart and ram is not None and V == 16 and look is None and _up(size, BLOCK) <= 2 * _up(size, V)
                      for look, size in zip(looks, sizes[1:])]
        steps = [V] + [BLOCK if flow else V for flow in self.flows]
        space = [_up(_up(size, step), 16) for size, step in zip(sizes[:-1], steps)] + [4 * _up(_up(sizes[-1], steps[-1]), 4)]
        area = max(a + b for a, b in zip(space, space[1:]))
        self.places = [0 if i % 2 == 0 else area - s for i, s in enumerate(space)]

        packed = [self._pack(*layer, depth) for layer, depth in zip(self.layers, depths)]     # for LOOK
        self.half = [len(table) > 0 for table, *_ in packed]    # which layers have weights of 4 bits
        need = sum(len(table) + sum(map(len, groups)) for table, groups, *_ in packed)
        self.in_ram = weight_bytes is not None and need > weight_bytes
        if self.in_ram and (ram is None or weight_bytes % (4 * PIECE) or ram_at % PIECE):
            raise ValueError(f"the model needs {need} bytes for its weights, there are {weight_bytes}")

        self.flows = [flow and self.in_ram for flow in self.flows]
        for i, flow in enumerate(self.flows):
            if flow:
                packed[i] = self._pack(*self.layers[i], None, flow=True)

        # Cut the layers into pieces: how many groups of answers, where, and which bytes.
        most, position, parts = weight_bytes // 2 if self.in_ram else None, 0, []
        for i, (table, groups, *_) in enumerate(packed):
            first = 0
            if self.flows[i]:               # only its table goes to the weights memory
                table += bytes(-len(table) % PIECE)
                parts.append((i, 0, 0, len(parts) % 2 * most, table, groups))
                continue
            while first < len(groups):
                start = table if first == 0 else b""
                count = min((most - len(start)) // len(groups[0]), 255) if self.in_ram else len(groups)
                if count < 1:
                    raise ValueError(f"layer {i + 1}: one group of answers does not fit in half of the weights memory")
                piece = start + b"".join(groups[first:first + count])
                if self.in_ram:
                    piece += bytes(-len(piece) % PIECE)
                    position = len(parts) % 2 * most
                parts.append((i, first, min(count, len(groups) - first), position, piece, b""))
                position += len(piece)
                first += count
        stored = b"".join(piece + more for *_, piece, more in parts)
        piece_at, at = [], ram_at // PIECE  # where each part starts in the RAM
        for *_, piece, more in parts:
            piece_at.append(at)
            at += (len(piece) + len(more)) // PIECE

        def go_to(place):                   # 24 bits. The highest bit looks like a minus sign
            return f"SET r0, {place - (place >> 23 << 24)}"

        def fetch(number):
            """The commands to bring this piece."""
            if not self.in_ram or number == len(parts) or not parts[number][4]:
                return []
            *_, place, piece, _ = parts[number]
            jump = number == 0 or self.flows[parts[number - 1][0]]      # else r0 is there already
            return [go_to(piece_at[number])] * jump + [f"SET r7, {place}", f"FETCH {len(piece) // PIECE}"]

        text = fetch(0)
        for number, (i, first, count, place, piece, _) in enumerate(parts):
            inputs, all_answers, look, name = *packed[i][2:], looks[i], i + 1
            answers, half = count * V, ", half" * self.half[i]
            save = self.places[i + 1]
            if self.flows[i]:
                size = 4 if i == len(self.layers) - 1 else 1
                text += [f"# Layer {name}: {inputs} inputs, {all_answers} answers", f"SHIFT {self.layers[i][2]}"]
                text += [f"SET r2, {place}", "TABLE r2"] * self.half[i]
                text += [go_to(piece_at[number] + len(piece) // PIECE), f"SET r1, {self.places[i]}", f"SET r3, {save}",
                         f"FLOW {size}, {inputs}, {all_answers}{', half' * self.half[i]}", *fetch(number + 1)]
                continue
            if first == 0:
                text += [f"# Layer {name}: {inputs} inputs, {all_answers} answers", f"SHIFT {self.layers[i][2]}",
                         f"SET r1, {self.places[i]}", f"SET r2, {place}", f"SET r3, {save}"]
                text += ["TABLE r2"] * self.half[i]
            else:
                text.append(f"SET r2, {place}")
            if look is None:                # a normal layer sees everything at once
                kind = "SCORE" if i == len(self.layers) - 1 else "LOOK"
                text += [f"{kind} 1, {inputs}, {answers}{half}", *fetch(number + 1)]
                continue
            window, stride, size, depth = look
            depth = depths[i][1] if depths[i] else depth
            along = (size - window) // stride + 1
            if first:                       # the whole picture again, for the next answers
                text += [f"SET r1, {self.places[i]}", f"SET r3, {save + first * V}"]
                name = f"{name}_{first}"
            text += [*fetch(number + 1), f"SET r4, {size * depth}", f"SET r5, {along}",
                     f"row{name}:", f"SET r6, {along}",
                     f"place{name}:", f"LOOK {window}, {window * depth}, {answers}{half}"]
            text += [f"ADD r3, {all_answers - answers}"] * (answers != all_answers)
            text += [f"ADD r1, {stride * depth}", f"LOOP r6, place{name}",
                     f"ADD r1, {stride * size * depth - along * stride * depth}", f"LOOP r5, row{name}"]
        self.text = "\n".join([*text, "STOP"])
        self.program = assemble(self.text, V)
        self.memory_bytes = area + (weight_bytes if self.in_ram else len(stored))
        self.stored, self.ram_at = np.frombuffer(stored, np.uint8), ram_at      # all weights
        if self.in_ram:
            ram.write(ram_at, self.stored)
        own = np.zeros(weight_bytes, np.uint8) if self.in_ram else self.stored
        if teams > 1:                       # only the first team needs the weights
            own = np.concatenate([own, np.zeros((teams - 1) * len(own), np.uint8)])
        self.machine = Engine(area, own, V, ram, teams)

    def _pack(self, w, b, shift, depth, flow=False):
        """One layer: (its list of 16 weights or nothing, [the bytes of each group of answers],
        inputs, answers). For a FLOW, the bytes are not in a list."""
        V, G = self.together, BLOCK if flow else self.together
        # Extra inputs are always 0, so their weights may be anything: use one from the list.
        values = np.unique(w)
        extra = 0 if len(values) > VALUES or 0 in values else values[0]
        if depth is not None and depth[0] != depth[1]:
            old, new = depth
            w = np.pad(w.reshape(-1, old, w.shape[1]), ((0, 0), (0, new - old), (0, 0)),
                       constant_values=extra).reshape(-1, w.shape[1])
        inputs, answers = _up(len(w), N), _up(w.shape[1], G)
        w = np.pad(w, ((0, inputs - len(w)), (0, answers - w.shape[1])), constant_values=extra)
        # An extra answer with such weights needs a very low bias to stay 0.
        b = np.pad(b, (0, answers - len(b)), constant_values=-(2**30) if extra else 0).astype("<i4")
        values = np.unique(w)
        half = len(values) <= VALUES and 4 * V + answers * (4 + _up(inputs, 2 * N) // 2) < answers * (4 + inputs)
        if half:
            w = np.searchsorted(values, w)
        table = np.pad(values, (0, 4 * V - len(values))).tobytes() if half else b""
        if flow:
            return table, flow_bytes(w, b, half), inputs, answers
        groups = [b[g:g + V].tobytes() + (pack(w[:, g:g + V], V) if half else w[:, g:g + V]).tobytes()
                  for g in range(0, answers, V)]
        return table, groups, inputs, answers

    def run(self, inputs):
        """Run on the simulated engine, one for each team at a time. Returns (scores, reports)."""
        inputs = np.asarray(inputs)
        if inputs.dtype != np.int8 or inputs.ndim != 2 or inputs.shape[1] != self.sizes[0]:
            raise ValueError(f"inputs must be rows of {self.sizes[0]} 8-bit whole numbers (int8)")
        scores, reports = [], []
        for first in range(0, len(inputs), self.teams):
            some = inputs[first:first + self.teams]
            starts = [t * self.machine.size for t in range(len(some))]
            self.machine.working = len(some)
            for start, one in zip(starts, some):
                self.machine.write(start + self.places[0], np.pad(one, (0, -len(one) % N)))
            reports.append(self.machine.run(self.program))
            scores += [self.machine.read(start + self.places[-1], (self.sizes[-1],)) for start in starts]
        return np.array(scores), reports


def for_fast_engine(model, together=N, weight_bytes=None, ram=None, ram_at=0, smart=True):
    """model, ready for the fast engine that works on so many answers at the same time. For the
    others see FastModel."""
    if isinstance(model, FastModel) or hasattr(model, "known"):        # or a StoryWriter
        if model.together == together and (weight_bytes is None or len(model.stored) <= weight_bytes and not model.in_ram):
            return model
        model = model.model
    return FastModel(model, together, weight_bytes, ram, ram_at, smart)
