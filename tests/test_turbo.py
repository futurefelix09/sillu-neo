"""Checks the fast simulator itself (hardware/turbo.py and hardware/turbo_c.py)."""

import json
import subprocess
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from hardware import turbo
from hardware.turbo_c import COMPILER, Teams
from hardware.verilog import BUILD, PROJECT, TOOLS, run_tool

# WORKERS that all do the same with other numbers, with every kind of calculation that Yosys
# knows, and memories of an odd size. The output mixes everything, so every mistake shows.
DESIGN = """
module busy #(parameter WIDE = 16)(input clk, input reset, output reg [63:0] mixed);
    localparam WORKERS = 16;
    reg [63:0] random;
    always @(posedge clk) random <= reset ? 64'h123456789abcdef1 : {random[62:0], ^(random & 64'hD800000000000000)};
    wire [63:0] results [0:WORKERS-1];
    reg [WIDE-1:0] ring [0:WORKERS-1];
    genvar i;
    integer k;
    generate for (i = 0; i < WORKERS; i = i + 1) begin : worker
        reg [WIDE-1:0] a, b;
        reg signed [WIDE-1:0] c;
        reg [4:0] turn;
        reg [7:0] own [0:40];           // everyone looks at another place
        reg [WIDE-1:0] same [0:19];     // everyone looks at the same place
        reg [5:0] at;
        reg [WIDE-1:0] left, right;
        reg [WIDE+7:0] left_2;
        wire [7:0] found = at < 41 ? own[at] : 8'd0;
        wire [WIDE-1:0] found_2 = random[9:5] < 20 ? same[random[9:5]] : 0;
        reg [WIDE-1:0] chosen, picked;
        always @* case (turn[2:0])
            0: chosen = a + b;     1: chosen = a - c;       2: chosen = a * b;      3: chosen = a << at;
            4: chosen = b >> at;   5: chosen = c >>> at;     6: chosen = ~(a ^ b); default: chosen = -c;
        endcase
        always @* begin
            picked = i * 3;
            if (turn[4]) picked = {found, 3'b101};
            else if (turn[3]) picked = found_2;
            else if (a < b) picked = {a[3:0], b[WIDE-1:4]};
        end
        wire [9:0] asks = {a < b, a <= b, c < $signed(b), c >= $signed(a), a == b, c != 5, &a[3:0], |b[5:2], ^a, !c};
        wire [WIDE-1:0] listed = {a, b, a ^ b, a & b, a | b, ~a, ~b, {WIDE{1'b1}}} >> (turn[2:0] * WIDE);
        // Each adds a number that is moved further. All keep their sign, one loses its highest bits,
        // in one some take only the low bits, and in one some begin higher up (these are no team).
        wire [WIDE+7:0] far = left_2 + ({{8{c[WIDE-1]}}, c} << (i % 5));
        wire [WIDE+1:0] cut = left_2[WIDE+1:0] + ({{2{c[WIDE-1]}}, c} << (i % 5));
        wire [WIDE+1:0] low = left_2[WIDE+1:0] + (i % 2 ? {{WIDE-4{b[5]}}, b[5:0]} : {{2{b[WIDE-1]}}, b});
        wire [WIDE+1:0] high = left_2[WIDE+1:0] + (i % 2 ? {b[WIDE-1:1], 3'b0} : {{2{b[WIDE-1]}}, b});
        wire [2:0] wide_asks = {|{a, b, a, b, c}, ^{a, b, c, a, b}, {a, b, c} == {b, a, c}};
        assign results[i] = {asks, wide_asks, 51'd0} ^ chosen ^ (listed << 7) ^ found ^ (left << 20) ^ {far ^ (cut << 3) ^ (low << 5) ^ (high << 6), 10'd0};
        always @(posedge clk) begin
            if (reset) begin a <= i * 7; b <= i + 1; c <= -i; turn <= i; ring[i] <= i * 5;
                             at <= i; end
            else begin
                turn <= turn + random[2:0] + (i & 1);
                if (random[3]) a <= picked + ring[i];
                if (random[4] | turn[1]) b <= chosen;
                at <= random[i +: 6] ^ turn;
                left_2 <= {left_2, random[i]};
                c <= b;                                      // b and c hand their numbers on
                ring[i] <= ring[(i + 1) % WORKERS] ^ a;      // and here they go in a circle
            end
            if (turn[0]) own[at] <= chosen[7:0];
            else if (turn[1]) own[at][5:3] <= b[2:0];
            if (random[6]) begin
                same[random[14:10]] <= a;
            end else if (random[7]) same[random[14:10]][5:2] <= b[3:0];
        end
        always @(posedge clk) begin left <= right; right <= left; end       // these two swap
        integer n;
        initial begin left_2 = i; left = i * 9 + 1; right = ~i; for (n = 0; n < 41; n = n + 1) own[n] = 0; for (n = 0; n < 20; n = n + 1) same[n] = 0; end
    end endgenerate
    reg [63:0] all;
    always @* begin all = 0; for (k = 0; k < WORKERS; k = k + 1) all = {all[60:0], all[63:61]} ^ results[k]; end
    always @(posedge clk) mixed <= reset ? 0 : {mixed[62:0], mixed[63]} ^ all;
endmodule
"""
HOST = """using System;static class Host{static void Main(){var c=new Chip();c.Wake();c.Set_reset(1);c.Tick();c.Tick();c.Set_reset(0);
for(int i=0;i<3000;i++){c.Tick();Console.WriteLine(c.Get_mixed().ToString("x16"));}Environment.Exit(0);}}"""
# This one lets the chip run alone. It stops when "quiet" changes, or after "most" ticks.
STOPPER = """module stopper(input clk, input reset, output reg [15:0] count, output wire quiet);
    always @(posedge clk) count <= reset ? 0 : count + 1;
    assign quiet = count[6:0] < 100;
endmodule"""
STOPPER_HOST = """using System;static class Host{static void Main(){var c=new Chip();c.Wake();c.Set_reset(1);c.Tick();c.Tick();c.Set_reset(0);
for(int i=0;i<40;i++){int most=i%4==3?10:1000;int did=c.Go(most);Console.WriteLine(did+" "+c.Get_count()+" "+c.Get_quiet());}Environment.Exit(0);}}"""
BENCH = """module bench; reg clk = 0, reset = 1; wire [63:0] mixed; integer i;
busy #(.WIDE(`WIDE)) one(clk, reset, mixed);
initial begin repeat (2) begin #1 clk = 1; #1 clk = 0; end reset = 0;
for (i = 0; i < 3000; i = i + 1) begin #1 clk = 1; #1 clk = 0; $display("%h", mixed); end end endmodule"""


@unittest.skipUnless(TOOLS.exists() and turbo.COMPILER.exists(), "the simulators are not here")
class TurboTests(unittest.TestCase):
    def test_every_way_gives_the_same(self):
        """Numbers of 9 to 40 bits, with teams and without, with 1 thread and with 3."""
        BUILD.mkdir(exist_ok=True)
        for wide in (9, 16, 27, 40):
            with self.subTest(wide=wide), tempfile.TemporaryDirectory(dir=BUILD) as folder:
                folder = Path(folder)
                design, host, bench, program = (folder / n for n in ("busy.v", "host.cs", "bench.v", "bench.vvp"))
                design.write_text(DESIGN)
                host.write_text(HOST)
                bench.write_text(BENCH)
                run_tool("iverilog", "-g2005", f"-DWIDE={wide}", "-s", "bench", "-o", program, design, bench)
                right = run_tool("vvp", "-n", program).split()
                self.assertEqual(len(set(right)), 3000)

                def fast(way):
                    use_c, threads = way
                    program = turbo.build([design], "busy", host, f"test_{wide}_{threads}_{use_c}",
                                          settings=dict(WIDE=wide), threads=threads, use_c=use_c)
                    return subprocess.run([str(program)], capture_output=True, text=True, check=True).stdout.split()
                ways = [(use_c, threads) for use_c in (True, False) for threads in (1, 3) if COMPILER.exists() or not use_c]
                with ThreadPoolExecutor(4) as pool:
                    for way, said in zip(ways, pool.map(fast, ways)):
                        self.assertTrue(said == right, way)

    def test_runs_until_something_happens(self):
        right, now, quiet = [], 0, True         # after a tick, a wire shows what it was during that tick
        for i in range(40):
            did, before = 0, quiet
            while did < (10 if i % 4 == 3 else 1000):
                quiet = now % 128 < 100
                now, did = now + 1, did + 1
                if quiet != before:
                    break
            right.append(f"{did} {now} {int(quiet)}")
        BUILD.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=BUILD) as folder:
            design, host = Path(folder) / "stopper.v", Path(folder) / "host.cs"
            design.write_text(STOPPER)
            host.write_text(STOPPER_HOST)
            for use_c, threads in ((True, 1), (True, 3), (False, 1), (False, 3)):
                if COMPILER.exists() or not use_c:
                    program = turbo.build([design], "stopper", host, f"test_go_{threads}_{use_c}", threads=threads,
                                          use_c=use_c, stops=("quiet",))
                    said = subprocess.run([str(program)], capture_output=True, text=True, check=True).stdout.splitlines()
                    self.assertEqual(said, right, (use_c, threads))

    @unittest.skipUnless(COMPILER.exists(), "there is no C compiler")
    def test_finds_the_teams(self):
        """The workers of the test design must really become teams, or the test above says little."""
        with tempfile.TemporaryDirectory(dir=BUILD) as folder:
            design, netlist = Path(folder) / "busy.v", Path(folder) / "busy.json"
            design.write_text(DESIGN)
            run_tool("yosys", "-q", "-p", f"read_verilog {design.relative_to(PROJECT).as_posix()}; hierarchy -check -top busy; "
                     "proc; flatten; opt; wreduce; peepopt; opt_clean; dffunmap; memory_collect; opt_clean; "
                     f"write_json {netlist.relative_to(PROJECT).as_posix()}")
            found = Teams(json.loads(netlist.read_text())["modules"]["busy"])
        moved, real = [], found._stretch
        found._stretch = lambda forms, *more: (moved.append(forms), real(forms, *more))[1]
        found.source(1)
        self.assertEqual([len(forms) for forms in moved], [16, 16, 16])     # "far", "cut" and "low"
        self.assertGreater(len(found.cell_team), 0.6 * len(found.cells))
        self.assertGreaterEqual(len(found.register_team), 64)
        self.assertEqual(len(found.memory_team), 32)


if __name__ == "__main__":
    unittest.main()
