// Test bench (simulation only): gives one calculator every possible pair of
// 8-bit numbers and prints its running total. Python checks the totals.
module test_calculator;
    reg clk = 0, reset = 1, step = 0, clear = 0;
    reg [16:0] pair = 0;
    wire signed [31:0] total;
    always #5 clk = ~clk;

    calculator dut (
        .clk(clk), .reset(reset), .step(step), .pass(step), .clear(clear), .set(1'b0),
        .set_value(32'd0), .a_in(pair[15:8]), .b_in(pair[7:0]),
        .a_real_in(1'b1), .b_real_in(1'b1), .a_out(), .b_out(),
        .a_real_out(), .b_real_out(), .total(total)
    );

    initial begin
        repeat (2) @(negedge clk);
        reset = 0;
        step = 1;
        for (pair = 0; pair < 65536; pair = pair + 1) begin
            @(negedge clk);
            $display("%0d", total);
        end
        $finish;
    end
endmodule
