// Test bench (simulation only): plays the part of a camera. It sends pictures
// over the serial wire, one at a time, and prints each answer. With WHEELS > 1,
// the picture that completes a meter gets one answer per wheel.
`timescale 1ns / 1ps
module test_soc;
    parameter PICTURES = 1;
    parameter PIXELS = 400;
    parameter TICKS_PER_BIT = 32;
    parameter WHEELS = 1;

    reg clk = 0, reset = 1, to_chip = 1;
    wire from_chip, stuck;
    always #5 clk = ~clk;

    board dut (.clk(clk), .reset(reset), .serial_in(to_chip),
               .serial_out(from_chip), .stuck(stuck));

    reg [7:0] pixels [0:PICTURES*PIXELS-1];
    reg [1023:0] name;
    reg [7:0] answer;
    integer picture, pixel, i, k, left, ticks = 0, begin_tick;
    always @(posedge clk) ticks = ticks + 1;

    initial begin
        if ($value$plusargs("pictures=%s", name)) $readmemh(name, pixels);
        repeat (4) @(negedge clk);
        reset = 0;
        for (picture = 0; picture < PICTURES; picture = picture + 1) begin
            for (pixel = 0; pixel < PIXELS; pixel = pixel + 1) begin
                to_chip = 0;
                repeat (TICKS_PER_BIT) @(negedge clk);
                for (i = 0; i < 8; i = i + 1) begin
                    to_chip = pixels[picture*PIXELS + pixel][i];
                    repeat (TICKS_PER_BIT) @(negedge clk);
                end
                to_chip = 1;
                repeat (TICKS_PER_BIT) @(negedge clk);
            end
            for (left = (picture % WHEELS == WHEELS - 1) ? WHEELS : 1; left > 0; left = left - 1) begin
                begin_tick = ticks;
                while (from_chip !== 1'b0) begin
                    @(negedge clk);
                    if (stuck === 1'b1 || ticks - begin_tick > 200000) begin
                        $display("PROBLEM stuck=%b", stuck);
                        $finish;
                    end
                end
                k = ticks - begin_tick;
                repeat (TICKS_PER_BIT / 2) @(negedge clk);
                for (i = 0; i < 8; i = i + 1) begin
                    repeat (TICKS_PER_BIT) @(negedge clk);
                    answer[i] = from_chip;
                end
                repeat (TICKS_PER_BIT) @(negedge clk);
                $display("ANSWER %c ticks=%0d", answer, k);
                if (answer == "E") $finish;
            end
        end
        $finish;
    end
endmodule
