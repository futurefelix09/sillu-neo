// Gives the divider of the painter many divisions, and compares every answer with the
// simulator's own division, and the time with what it should take. Half of them are right at
// the edges where an answer just fits in a few bits, or just does not.
module test_divide;
    parameter integer COUNT = 1000, SEED = 1;
    localparam integer SHORT = 21, MIDDLE = 27;
    reg clk = 0, reset = 1, start = 0;
    always #5 clk = !clk;
    reg  [51:0] top;
    reg  [34:0] bottom;
    wire        busy;
    wire [51:0] answer;
    divide #(.N(52), .D(35), .Q(51), .STEP(3), .SHORT(SHORT), .MIDDLE(MIDDLE)) dut (.clk(clk),
        .reset(reset), .start(start), .top(top), .bottom(bottom), .busy(busy), .answer(answer));

    integer i, ticks, seed, wrong, fits_21, fits_27, others;
    reg [63:0] size, share, number;
    reg [51:0] right;
    initial begin
        seed = SEED;
        {wrong, fits_21, fits_27, others} = 0;
        repeat (2) @(negedge clk);
        reset = 0;
        for (i = 0; i < COUNT; i = i + 1) begin
            number = {$random(seed), $random(seed)};
            bottom = number[34:0] >> ($random(seed) & 31);
            if (bottom == 0) bottom = 1;
            number = {$random(seed), $random(seed)};
            size = number[50:0] >> ($random(seed) & 63) % 51;
            if (i % 2) begin                // bottom * 2^21 or 2^27, and a little more or less
                size = ({29'd0, bottom} << (i % 4 == 1 ? SHORT : MIDDLE)) + (($random(seed) & 7) - 4);
                if (size >> 51 != 0) size = {13'd0, {51{1'b1}}};
            end
            share = size / bottom;
            top = $random(seed) & 1 ? ~size[51:0] : size[51:0];
            right = top[51] ? ~share[51:0] : share[51:0];
            start = 1;
            @(negedge clk);
            start = 0;
            ticks = 0;
            while (busy) begin
                ticks = ticks + 1;
                @(negedge clk);
            end
            if (share >> SHORT == 0) fits_21 = fits_21 + 1;
            else if (share >> MIDDLE == 0) fits_27 = fits_27 + 1;
            else others = others + 1;
            if (answer !== right || ticks != (share >> SHORT == 0 ? 7 : share >> MIDDLE == 0 ? 9 : 17)) begin
                wrong = wrong + 1;
                if (wrong < 5) $display("%h / %h gave %h after %0d, not %h", top, bottom, answer, ticks, right);
            end
        end
        $display("WRONG %0d of %0d: %0d %0d %0d", wrong, COUNT, fits_21, fits_27, others);
        $finish;
    end
endmodule
