"""Checks the fast AI engine of Sillu Neo: the same answers as before, and circuits that do
exactly what Python says, on the same tick."""
import re
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from chip import compile_model
from chip.engine import Engine, FastModel, assemble, for_fast_engine
from chip.half import half_size, similar
from chip.ram import Ram, times
from hardware.verilog import BUILD, HERE, PROJECT, TOOLS, run_tool
from tests.test_images import DESIGN, random_model

RAM_FILES = [HERE / "ram.v", HERE / "test_ram.v"]
FILES = [HERE / "test_fast_engine.v", HERE / "fast_engine.v", HERE / "flow.v", HERE / "helper.v", *RAM_FILES]


RAM_SETTINGS = "MHZ WAIT EVERY REST RAM_WORDS BASE MORE_TEAMS".split()


def bank_words(weights, together=4):
    """The weights as hexadecimal words, for each of the four (or 16) banks."""
    return [[f"{w:08x}" for w in bank.tolist()] for bank in weights.view("<u4").reshape(-1, together).T]


def as_yosys_reads_it(here, settings):
    """The circuits that Yosys makes of the engine. A chip is made of these, and a simulator
    may accept Verilog that means something else to Yosys. Returns the files to simulate."""
    bench = (HERE / "test_fast_engine.v").read_text()
    start, end = bench.index("fast_engine #("), bench.index(") dut (")
    (PROJECT / here / "bench.v").write_text(bench[:start] + "gates dut (" + bench[end + len(") dut ("):])
    names = {"input": "clk reset start [1:0]more_teams host_use host_write [31:0]host_address [31:0]host_data_in "
                      "change_command change_weight [31:0]change_address [31:0]change_data "
                      f"far_taken far_answer [{32 * settings['TOGETHER'] - 1}:0]far_row",
             "output": "running done error [31:0]ticks [31:0]host_data_out far_ask [26:0]far_at far_half far_upper"}
    ports = [(way, *re.fullmatch(r"(\[\d+:0\])?(\w+)", n).groups("")) for way, ns in names.items() for n in ns.split()]
    (PROJECT / here / "top.v").write_text(
        f"module gates({', '.join(' '.join(p) for p in ports)});\n"
        f"fast_engine #({', '.join(f'.{k}({v})' for k, v in settings.items() if k not in RAM_SETTINGS)}) engine "
        f"({', '.join(f'.{n}({n})' for *_, n in ports)});\nendmodule\n")
    engine = " ".join((HERE / name).relative_to(PROJECT).as_posix() for name in ("fast_engine.v", "flow.v", "helper.v"))
    big = settings["MEMORY_BYTES"] * settings["TEAMS"] > 4096       # then the memories stay whole
    run_tool("yosys", "-q", "-p", f"read_verilog {engine} {(here / 'top.v').as_posix()}; hierarchy -check -top gates; "
             f"proc; flatten; opt; wreduce; peepopt; memory{' -nomap' * big}; opt; check -assert; "
             f"write_verilog -noattr {(here / 'gates.v').as_posix()}")
    return [PROJECT / here / "bench.v", PROJECT / here / "gates.v", *RAM_FILES]


def circuits(program, data, weights, turns=1, gates=False, together=4, ram=None, teams=1, working=None):
    """Run the Verilog. ram: (Ram, first address, bytes) of what the RAM must have. teams, working: like Engine.
    Returns, for each turn, (memory, ticks, error)."""
    BUILD.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=BUILD) as folder:
        here = Path(folder).relative_to(PROJECT)
        room = max(64, 1 << (len(program) - 1).bit_length())
        files = {"PROGRAM_FILE": [f"{w:08x}" for w in list(program) + [0x30000000] * (room - len(program))]}
        files |= {f"weights_{i:x}.hex": words for i, words in enumerate(bank_words(weights[:weights.size // teams], together))}
        for t in range(1, teams):
            files |= {f"weights_{i:x}_{t}.hex": words for i, words in enumerate(bank_words(weights.reshape(teams, -1)[t], together))}
        (PROJECT / here / "data").write_text("\n".join(f"{w:08x}" for w in data.view("<u4").tolist()))
        settings = {"MEMORY_BYTES": data.size // teams, "WEIGHT_BYTES": weights.size // teams, "PROGRAM_WORDS": room,
                    "TOGETHER": together, "TEAMS": teams, "MORE_TEAMS": (working or teams) - 1,
                    "WEIGHTS": f'"{(here / "weights_").as_posix()}"'}
        more = []
        if ram:
            mhz, wait, every, rest = times(ram[0].mhz)
            settings |= {"HAS_RAM": 1, "MHZ": mhz, "WAIT": wait, "EVERY": every, "REST": rest,
                         "RAM_WORDS": ram[2] // 4, "BASE": ram[1]}
            files["ram"] = [f"{w:08x}" for w in ram[0].read(*ram[1:]).view("<u4").tolist()]
            more = [f"+ram={(here / 'ram').as_posix()}"]
        for name, words in files.items():
            (PROJECT / here / name).write_text("\n".join(words))
        settings["PROGRAM_FILE"] = f'"{(here / "PROGRAM_FILE").as_posix()}"'
        run_tool("iverilog", "-g2005", "-Wall", "-Wno-timescale", "-s", "test_fast_engine",
                 *(f"-Ptest_fast_engine.{k}={v}" for k, v in settings.items()),
                 "-o", PROJECT / here / "engine.vvp", *(as_yosys_reads_it(here, settings) if gates else FILES))
        output = run_tool("vvp", "-n", PROJECT / here / "engine.vvp", f"+data={(here / 'data').as_posix()}",
                          f"+answer={(here / 'answer').as_posix()}", f"+turns={turns}", *more)
        results = re.findall(r"RESULT done=1 error=(.) ticks=(\d+)", output)
        words = (PROJECT / here / "answer").read_text().split()
    if len(results) != turns or any("x" in w for w in words):
        raise RuntimeError("the engine did not finish, or its memory has unknown numbers\n" + output[-500:])
    memories = np.array([int(w, 16) for w in words], dtype="<u4").reshape(turns, -1)
    return [(m.copy().view(np.uint8), int(t), e == "1") for m, (e, t) in zip(memories, results)]


def random_program(rng, size, weights, together=4):
    """LOOKs of every shape. Some follow each other at once, others wait for a SHIFT."""
    lines, free = ["SET r7, 2", "again:"], 0
    for _ in range(int(rng.integers(2, 6))):
        lines += [f"SHIFT {rng.integers(0, 20)}"]
        if len(lines) == 3 or rng.random() < 0.6:       # new weights for the small ones
            lines += [f"SET r2, {4 * together * rng.integers(0, weights // (4 * together))}", "TABLE r2"]
        half = size // 2                    # inputs in one half, answers in the other
        read, save = (0, half) if rng.random() < 0.5 else (half, 0)
        free = save
        for _ in range(int(rng.integers(1, 5))):
            rows, words = int(rng.integers(1, 6)), int(rng.choice([1, 2, 3, 4, 5, 8, 9, 12, 16]))
            groups = int(rng.choice([1, 1, 2, 3, 5, 8]))
            whole, small = rng.random() < 0.3, rng.random() < 0.5
            rows_of_weights = 1 + (-(-rows * words // 2) if small else rows * words)
            need = groups * together * (4 if whole else 1)
            free = -(-free // 16) * 16 if whole else free
            if rows * words * 4 > half or free + need > save + half or groups * 4 * together * rows_of_weights > weights:
                continue
            step = int(rng.integers(0, (half - 4 * words) // (4 * max(rows - 1, 1)) + 1)) * 4
            start = read + int(rng.integers(0, (half - 4 * words - (rows - 1) * step) // 4 + 1)) * 4
            place = int(rng.integers(0, (weights - groups * 4 * together * rows_of_weights) // (4 * together) + 1)) * 4 * together
            lines += [f"SET r1, {start}", f"SET r2, {place}", f"SET r4, {step}"]
            lines += [f"SET r3, {free}"] if rng.random() < 0.5 or free == save or whole else []
            lines += [f"{'SCORE' if whole else 'LOOK'} {rows}, {4 * words}, {together * groups}{', half' * small}"]
            if f"SET r3, {free}" not in lines[-2]:
                lines[-1:-1] = [f"SET r3, {free}"]
            free += need
            if rng.random() < 0.3:          # the same place, without setting r3 again
                if free + need <= save + half:
                    lines += [lines[-1]]
                    free += need
    lines += ["LOOP r7, again", "STOP"]
    return assemble("\n".join(lines), together)


@unittest.skipUnless(TOOLS.exists(), "needs OSS CAD Suite")
class CircuitTests(unittest.TestCase):
    def compare(self, program, data, weights, turns=1, gates=False, together=4, ram=None, teams=1, working=None):
        engine = Engine(data.size // teams, weights.copy(), together, ram and ram[0], teams)
        engine.working = working or teams
        engine.write(0, data)
        for memory, ticks, error in circuits(program, data, weights, turns, gates, together, ram, teams, working):
            report = engine.run(program)
            self.assertFalse(error)
            np.testing.assert_array_equal(memory, engine.data)
            self.assertEqual(ticks, report.total_ticks)
        return report.multiplications

    def test_random_programs(self):
        rng = np.random.default_rng(2)
        jobs = []
        while len(jobs) < 160:              # from inputs without zeros to almost only zeros
            together = 4 if len(jobs) < 100 else 16
            size, weights = int(rng.choice([256, 512, 1024])), int(rng.choice([1024, 4096])) * together // 4
            program = random_program(rng, size, weights, together)
            data = rng.integers(0, 256, size, dtype=np.uint8)
            data[rng.random(size) < rng.choice([0, 0.3, 0.6, 0.9, 1])] = 0
            if len(program) <= 64:
                jobs.append((program, data, rng.integers(0, 256, weights, dtype=np.uint8), 2, len(jobs) % 10 == 0, together))
        with ThreadPoolExecutor(3) as pool:
            work = list(pool.map(lambda job: self.compare(*job), jobs))
        # Programs that do nothing would test nothing. In a small memory a few have no room for a LOOK.
        self.assertGreater(np.mean(np.array(work) > 0), 0.8)
        self.assertGreater(np.median(work), 2000)

    def test_biggest_numbers(self):
        """Every multiplication is -128 * -128 or -128 * 127, for many inputs."""
        data = np.full(1024, 128, dtype=np.uint8)
        weights = np.full(4 * (16 + 512 * 4), 128, dtype=np.uint8)
        weights[16 + 2048:] = 127
        text = "SHIFT 16\nSET r3, 512\nLOOK 1, 512, 16\nSET r3, 528\nSCORE 1, 512, 16\nSTOP"
        self.compare(assemble(text), data, weights)
        self.compare(assemble(text, 16), data, weights, together=16)
        weights[:] = 128                    # the same with small weights: number 8 is -128 and number 0 is 127
        weights[0], weights[8] = 127, 128
        weights[1024:] = 136
        weights[64 + 16 + 1024:] = 0
        half = "SET r2, 0\nTABLE r2\n" + text.replace("16\nS", "16, half\nS").replace("SHIFT 16, half", "SHIFT 16")
        self.compare(assemble(half), data, weights)
        self.compare(assemble(half, 16), data, weights, together=16)

    def test_rounding_at_the_edges(self):
        """Around the numbers where the answer becomes 127, with every shift."""
        for first in (0, 16):               # biases go straight to the answer
            biases, lines = [], ["SET r1, 1008"]
            for shift in range(first, first + 16):
                edge = (255 << shift) >> 1
                biases += [min(v, 2**31 - 1) for v in (edge - 1, edge, edge + 1)] + [-1 - shift, 0, 0, 0, 0]
                lines += [f"SHIFT {shift}", f"SET r2, {32 * (shift - first)}", "LOOK 1, 4, 4"]
            self.compare(assemble("\n".join([*lines, "STOP"])), np.zeros(1024, np.uint8),
                         np.array(biases, dtype="<i4").view(np.uint8).copy())

    def test_small_and_normal_weights_take_turns(self):
        """The next LOOK or TABLE is already there while the engine still works on the last one."""
        rng = np.random.default_rng(4)
        for together in (4, 16):
            row, looks = 4 * together, []
            for i, half in enumerate((1, 0, 1, 1, 0, 0, 1)):
                table = [f"SET r2, {row * i}", "TABLE r2"] if i in (0, 3, 6) else []
                looks += [*table, f"SET r2, {row * i}", f"SCORE 1, {64 if i % 2 else 36}, {4 * together}" + ", half" * half]
            program = assemble("\n".join(["SHIFT 0", "SET r3, 1024", *looks, "STOP"]), together)
            self.compare(program, rng.integers(1, 256, 4096, dtype=np.uint8),
                         rng.integers(0, 256, 80 * row, dtype=np.uint8), together=together)

    def test_loops_with_any_number(self):
        text = "\n".join(f"SET r{i}, {n}\none{i}:\nADD r{i}, 0\nLOOP r{i}, one{i}" for i, n in enumerate((5, 1, 0, -2, 3, 2)))
        self.compare(assemble(text + "\nSTOP"), np.zeros(256, np.uint8), np.zeros(256, np.uint8))

    def test_real_layers(self):
        for seed, side, design, answers in ((0, 14, DESIGN, 10), (2, 16, ((5, 8, 1),), 3)):
            model, _, inputs = random_model(seed, side, design, answers)
            for together, model in ((4, model), (16, model), (4, half_size(model)), (16, half_size(model))):
                fast = FastModel(model, together)
                fast.machine.write(fast.places[0], inputs[0])
                self.compare(fast.program, fast.machine.data.copy(), fast.machine.weights, together=together)

    def test_weights_from_the_ram(self):
        """Real layers with a small weights memory, at every speed of the clock. The faster it is,
        the longer it must wait for the RAM."""
        jobs = []
        for seed, (together, mhz, room) in enumerate(((4, 40, 4096), (4, 500, 4096), (16, 40, 8192), (16, 1000, 8192),
                                                      (4, 1, 8192), (16, 200, 8192))):
            model, _, inputs = random_model(seed, 14, ((3, 8, 1), (3, 20, 2)), 240)
            model = half_size(model) if seed % 2 else model
            place = [0, 2047 << 20, 1 << 30, 77 * 128][seed % 4]
            fast = FastModel(model, together, room, Ram(2048, mhz), place, smart=seed != 3)
            self.assertTrue(fast.in_ram)
            fast.machine.write(fast.places[0], inputs[0])
            size = -(-len(fast.stored) // 512) * 512
            data = fast.machine.data            # Yosys wants a memory of 2, 4, 8... rows
            data = np.pad(data, (0, (1 << (len(data) - 1).bit_length()) - len(data)))
            jobs.append((fast.program, data, fast.machine.weights, 2, seed in (1, 2), together,
                         (fast.machine.ram, place, size)))
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(lambda job: self.compare(*job), jobs))

    def test_fetching_never_disturbs_a_look(self):
        """Two LOOKs need the same half of the weights memory, and a FETCH already wants to fill
        it again. One LOOK works and the other one waits."""
        rng = np.random.default_rng(6)
        for together in (4, 16):
            row = 4 * together
            half, place = 64 * row, 3 << 20
            ram = Ram(8, 40)
            ram.write(place, rng.integers(0, 256, 4 * half, dtype=np.uint8))
            look = ["SET r2, 0", f"SCORE 1, 64, {3 * together}"]
            text = ["SET r3, 1024", f"SET r0, {place // 128}", "SET r7, 0", f"FETCH {half // 128}", *look,
                    look[1], f"FETCH {half // 128}", *look, "SET r1, 64", look[1], f"SET r7, {half}", f"FETCH {half // 128}",
                    f"SET r2, {half}", look[1], "SET r7, 0", "SET r2, 0", "SHIFT 0", look[1], f"FETCH {half // 128}", "STOP"]
            self.compare(assemble("\n".join(text), together), rng.integers(1, 256, 4096, dtype=np.uint8),
                         np.zeros(2 * half, np.uint8), 2, together == 4, together, (ram, place, 4 * half))

    def test_smart_fetching(self):
        """FLOWs of every shape, at every speed of the clock: with few and many zeros, short and whole
        answers, small and normal weights, and with other commands around them."""
        rng, jobs = np.random.default_rng(9), []
        for case in range(24):
            mhz, room = int(rng.choice([1, 40, 200, 500, 1000])), int(rng.choice([4096, 8192, 32768]))
            words, blocks = [int(rng.choice(some)) for some in ([1, 3, 4, 5, 17, 64, 100], [1, 2, 3, 5])]
            size, half, place = [1, 4][case // 2 % 2], case % 2, [0, 2047 << 20, 1 << 30, 77 * 128][case % 4]
            save = -(-4 * words // 16) * 16
            data = rng.integers(0, 256, 1 << (save + 64 * blocks * size + 63).bit_length(), dtype=np.uint8)
            data[:save][rng.random(save) < [0.8, 0, 0.5, 1, 0.98][case % 5]] = 0
            biases = rng.integers(-2**22, 2**22, (blocks, 64)).astype("<i4")
            stored = [rng.integers(0, 256, 128, dtype=np.uint8).tobytes()]
            stored += [b.tobytes() + rng.integers(0, 256, 4 * words * (32 if half else 64), dtype=np.uint8).tobytes() for b in biases]
            stored = np.frombuffer(b"".join(stored), np.uint8)
            ram = Ram(2048, mhz)
            ram.write(place, stored)
            first = place // 128
            table = [f"SET r0, {first - (first >> 23 << 24)}", "SET r7, 0", "FETCH 1", "SET r2, 0", "TABLE r2"]
            flow = f"FLOW {size}, {4 * words}, {64 * blocks}{', half' * half}"
            text = [f"SHIFT {rng.integers(8, 20)}", *table, f"SET r3, {save}", flow]
            if case % 3 == 0:               # then others at once: they must wait
                text += [flow, *table, "SET r2, 0", "SET r4, 0", f"LOOK 1, {4 * min(words, 12)}, 16", "FETCH 2"]
            jobs.append((assemble("\n".join([*text, "STOP"]), 16), data, np.zeros(room, np.uint8), 2, case in (4, 11), 16,
                         (ram, place, -(-len(stored) // 512) * 512 + 512)))
        # Many blocks with few inputs: the answers cannot be saved as fast as the RAM brings weights, so
        # a small ring gets full. And around them other commands, without a SHIFT or TABLE to wait for.
        ram = Ram(1, 40)
        ram.write(0, rng.integers(0, 256, 1 << 16, dtype=np.uint8))
        data = rng.integers(0, 128, 8192, dtype=np.uint8)
        text = "SET r3, 1024\nFLOW 4, 4, 1280\nSTOP"
        jobs.append((assemble(text, 16), data, np.zeros(4096, np.uint8), 2, False, 16, (ram, 0, 1 << 16)))
        text = """FETCH 1\nTABLE r2\nSET r7, 16384\nFETCH 128\nSET r3, 1024\nFLOW 1, 64, 128
                  SET r2, 16384\nSCORE 1, 64, 64\nSHIFT 3\nFLOW 1, 64, 64, half\nFETCH 64\nSTOP"""
        jobs.append((assemble(text, 16), data, np.zeros(32768, np.uint8), 2, False, 16, (ram, 0, 1 << 16)))
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(lambda job: self.compare(*job), jobs))

    def test_bad_commands_stop_it(self):
        for bad in (0x30000000, 0x50000000, 0x18000000, 0xB0000001, 0xC1010001, 0xF << 28 | 1 << 24 | 1 << 16 | 1):
            program = [*assemble("SHIFT 0\nSET r3, 64\nLOOK 1, 4, 4\nSHIFT 0"), bad]
            _, _, error = circuits(program + [0] * 2, np.zeros(256, np.uint8), np.zeros(256, np.uint8))[0]
            self.assertEqual(error, bad >> 28 != 0xF)


class ModelTests(unittest.TestCase):
    def test_the_same_answers_as_before(self):
        rng = np.random.default_rng(1)
        for seed, side, design, answers in ((0, 14, DESIGN, 10), (1, 18, ((3, 4, 1), (3, 8, 1), (3, 16, 2)), 4),
                                            (3, 14, ((2, 8, 2), (2, 4, 1)), 9)):
            model, _, inputs = random_model(seed, side, design, answers)
            scores, reports = for_fast_engine(model).run(inputs[:5])
            self.assertTrue(np.array_equal(scores, model.scores(inputs[:5])))
            wide, faster = for_fast_engine(model, 16).run(inputs[:5])
            self.assertTrue(np.array_equal(wide, scores))
            self.assertLess(faster[0].total_ticks, reports[0].total_ticks)
            self.assertLess(reports[0].total_ticks, model.run(inputs[:1])[1][0].total_ticks / 4)
        for sizes in ((10, 12, 6, 5), (48, 32, 4), (7, 3), (33, 70, 2)):
            layers = [(rng.standard_normal((a, b)), rng.standard_normal(b) if a != 10 else None)
                      for a, b in zip(sizes, sizes[1:])]
            inputs = rng.integers(-128, 128, (20, sizes[0]), dtype=np.int8) * (rng.random((20, sizes[0])) < 0.6)
            model = compile_model(layers, inputs, grid_size=4, one_at_a_time=True)
            for together in (4, 16):
                self.assertTrue(np.array_equal(for_fast_engine(model, together).run(inputs)[0], model.run(inputs)[0]))

    def test_half_size(self):
        """Weights of 4 bits: about half the memory, and exactly the answers that Python expects."""
        for seed, side, design, answers in ((0, 14, DESIGN, 10), (1, 18, ((3, 4, 1), (3, 20, 1), (3, 12, 2)), 4)):
            model, _, inputs = random_model(seed, side, design, answers)
            small = half_size(model)
            self.assertFalse(np.array_equal(small.scores(inputs), model.scores(inputs)))
            for together in (4, 16):
                before, after = for_fast_engine(model, together), for_fast_engine(small, together)
                self.assertFalse(any(before.half))
                self.assertTrue(after.half[-1] and after.half[-2])
                self.assertLess(len(after.machine.weights), 0.7 * len(before.machine.weights))
                scores, reports = after.run(inputs[:5])
                self.assertTrue(np.array_equal(scores, small.scores(inputs[:5])))
                self.assertTrue(np.array_equal(small.run(inputs[:5])[0], scores))
                # At its full size it reads only the half that it needs.
                if together == 16:
                    self.assertLess(reports[0].bytes_loaded, before.run(inputs[:1])[1][0].bytes_loaded)
        rng = np.random.default_rng(1)
        for sizes in ((48, 32, 4), (33, 70, 2), (100, 37, 50, 3)):      # some need extra inputs and answers
            layers = [(rng.standard_normal((a, b)), rng.standard_normal(b)) for a, b in zip(sizes, sizes[1:])]
            inputs = rng.integers(-128, 128, (20, sizes[0]), dtype=np.int8)
            small = half_size(compile_model(layers, inputs, grid_size=4, one_at_a_time=True))
            for together in (4, 16):
                self.assertTrue(np.array_equal(for_fast_engine(small, together).run(inputs)[0], small.run(inputs)[0]))

    def test_extra_answers_stay_0(self):
        """Also when 0 is not in the list of weights. The next layer sees the extra answers."""
        rng = np.random.default_rng(3)
        model, _, inputs = random_model(6, 14, ((3, 20, 1), (3, 12, 2)), 5)
        model.layers = [(rng.integers(1, 17, w.shape).astype(np.int8), b, shift) for w, b, shift in model.layers]
        model._write_program()
        for together in (4, 16):
            fast = for_fast_engine(model, together)
            self.assertTrue(all(fast.half))
            self.assertTrue(np.array_equal(fast.run(inputs[:4])[0], model.scores(inputs[:4])))

    def test_17_weights_stay_as_they_are(self):
        model, _, inputs = random_model(7)
        for count in (16, 17):
            model.layers = [((np.arange(w.size) % count - 5).reshape(w.shape).astype(np.int8), b, shift)
                            for w, b, shift in model.layers]
            fast = for_fast_engine(model)
            self.assertEqual(fast.half, [count == 16] * len(model.layers))
            self.assertTrue(np.array_equal(fast.run(inputs[:2])[0], model.scores(inputs[:2])))

    def test_similar_weights(self):
        rng = np.random.default_rng(2)
        weights = np.clip(np.rint(rng.laplace(0, 20, (300, 40))), -127, 127).astype(np.int8)
        chosen = similar(weights)
        self.assertEqual((chosen.dtype, len(np.unique(chosen))), (np.int8, 16))
        self.assertLess(np.square(chosen.astype(float) - weights).mean(), 0.02 * np.square(weights.astype(float)).mean())
        for value in np.unique(weights):    # the same weight always becomes the same one, the nearest
            new = np.unique(chosen[weights == value])
            self.assertEqual(len(new), 1)
            self.assertEqual(abs(int(new[0]) - int(value)), np.abs(np.unique(chosen).astype(int) - value).min())
        few = weights // 32 * 32
        self.assertIs(similar(few), few)
        self.assertEqual(np.unique(similar(np.array([[-128, 127] + list(range(16))], np.int8)))[[0, -1]].tolist(), [-128, 127])

    def test_zeros_cost_nothing(self):
        """Only inputs that are not 0 are multiplied."""
        weights = np.ones(16 + 4 * 64, dtype=np.uint8)
        program = assemble("SHIFT 0\nSET r3, 64\nSCORE 1, 64, 4\nSTOP")
        ticks = []
        for some in (0, 16, 64):
            engine = Engine(128, weights)
            engine.write(0, np.array([1] * some + [0] * (64 - some), dtype=np.int8))
            report = engine.run(program)
            self.assertEqual(report.multiplications, 4 * some)
            self.assertEqual(engine.read(64, (4,)).tolist(), [0x01010101 + some] * 4)
            ticks.append(report.total_ticks)
        self.assertEqual(ticks[2] - ticks[1], 12)

    def test_mistakes_are_noticed(self):
        for text, problem in (("SET r1, 2\nLOOK 1, 4, 4", "whole word"), ("SET r3, 4\nSCORE 1, 4, 4", "whole word"),
                              ("SET r1, 4096\nLOOK 1, 4, 4", "outside"), ("SET r2, 4096\nLOOK 1, 4, 4", "outside"),
                              ("SET r2, 4\nTABLE r2", "whole word"), ("SET r2, 4096\nTABLE r2", "outside"),
                              ("LOOK 1, 4, 4\nLOOK 1, 4, 4", "after the last SHIFT")):
            with self.assertRaisesRegex(ValueError, problem):
                Engine(256, np.zeros(256, np.uint8)).run(assemble(text + "\nSTOP"))
        for text in ("LOOK 0, 4, 4", "LOOK 1, 6, 4", "LOOK 1, 4, 1024", "SHIFT 32", "TABLE r1", "LOOK 1, 4, 4, 2", "SET r8, 1", "ONE r1, 4"):
            with self.assertRaises(ValueError):
                assemble(text)


if __name__ == "__main__":
    unittest.main()
