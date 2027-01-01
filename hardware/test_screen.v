// Test bench (simulation only): writes down when each signal for the monitor changes.
// tests/test_screen_and_sound.py uses this.
`timescale 1ns / 1ps
module test_screen;
    reg clk = 0, reset = 1;
    wire next_line, next_picture, seen;
    screen dut (.clk(clk), .reset(reset), .on(1'b1), .beat(1'b1), .first(1'b1), .reading(), .may_draw(), .rests(), .drawing_starts(1'b0),
                .ask(), .ask_at(), .ask_row(), .can_read(1'b1), .pixels(128'd0), .fresh(1'b0),
                .background(16'd0), .has_picture(1'b0), .late(), .colour(),
                .next_line(next_line), .next_picture(next_picture), .seen(seen));
    always #5 clk = ~clk;
    integer ticks = 0;
    reg [2:0] before = 0;
    initial begin
        repeat (3) @(negedge clk);
        reset = 0;
        while (ticks < 2 * 1056 * 628) begin
            @(negedge clk);
            if ({next_picture, next_line, seen} !== before) $display("%0d %b", ticks, {next_picture, next_line, seen});
            before = {next_picture, next_line, seen};
            ticks = ticks + 1;
        end
        $finish;
    end
endmodule
