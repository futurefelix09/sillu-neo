// Divides whole numbers like long division on paper, a few bits of the answer
// per tick. Rounds down, also for negative numbers.
module divide #(
    parameter integer N = 36,              // bits of the number to divide, with its sign
    parameter integer D = 20,              // bits of the number to divide by (never negative)
    parameter integer Q = 18,              // bits of the answer, without its sign
    parameter integer STEP = 2,            // bits of the answer per tick
    // Most answers are small. If one surely fits in this many bits (0: do not look), only
    // those are worked out, which takes less time. Both must be multiples of STEP.
    parameter integer SHORT = 0, MIDDLE = 0
) (
    input  wire         clk, reset, start,
    input  wire [N-1:0] top,
    input  wire [D-1:0] bottom,
    output wire         busy,
    output wire [Q:0]   answer             // if it does not fit in Q bits, still 2^(Q-1) or more
);
    // For a negative number, flipping all bits before and after rounds down.
    wire [N-2:0] size = top[N-1] ? ~top[N-2:0] : top[N-2:0];
    // The answer fits in n bits exactly if what stands before the last n bits is smaller
    // than the number to divide by.
    wire short = SHORT != 0 && size >> SHORT < bottom;
    wire middle = MIDDLE != 0 && size >> MIDDLE < bottom;
    wire [D-1:0] ahead = short ? size >> SHORT : middle ? size >> MIDDLE : size >> Q;

    reg [Q-1:0] bits;                      // the top moves out as the answer moves in
    reg [D-1:0] rest;
    reg [5:0]   left;
    reg         flip;
    assign busy = left != 0;
    assign answer = {flip, flip ? ~bits : bits};

    // Every possible next digit (1 to 7, for 3 bits) is tried at the same time, and the largest
    // that fits is kept. One bit after the other would be a chain of gates 4 times as long.
    localparam DIGITS = 1 << STEP, M = D + STEP;
    wire [M-1:0] now = {rest, bits[Q-1 -: STEP]};
    wire [M*DIGITS-1:0] times;             // the number to divide by, times 0, 1, 2...
    wire [D*DIGITS-1:0] left_over;
    wire [DIGITS-1:0]   fits;
    genvar k;
    generate
        for (k = 0; k < DIGITS; k = k + 1) begin : digit
            if (k == 0) assign times[0 +: M] = 0;
            else if (k % 2 == 0) assign times[M*k +: M] = times[M*(k/2) +: M] << 1;
            else begin : odd
                reg [M-1:0] saved;
                wire [M-1:0] wide = bottom;
                always @(posedge clk) if (start) saved <= k == 1 ? wide : k == 7 ? (wide << 3) - wide : (wide << (k / 2)) + wide;
                assign times[M*k +: M] = saved;
            end
            wire [M:0] minus = {1'b0, now} - {1'b0, times[M*k +: M]};
            assign fits[k] = !minus[M];
            assign left_over[D*k +: D] = minus[D-1:0];
        end
    endgenerate
    // Pick like in a knockout: is it one of the upper half? Then of the upper quarter?
    reg [STEP-1:0]     best;
    reg [D*DIGITS-1:0] still;
    reg [DIGITS-1:0]   fit;
    integer i;
    always @* begin
        still = left_over;
        fit = fits;
        best = 0;
        for (i = STEP - 1; i >= 0; i = i - 1) if (fit[1 << i]) begin
            best[i] = 1'b1;
            still = still >> (D << i);
            fit = fit >> (1 << i);
        end
    end
    wire [D-1:0] next_rest = still[D-1:0];
    wire [Q-1:0] next_bits = {bits[Q-STEP-1:0], best};

    always @(posedge clk) begin
        if (reset) left <= 0;
        else if (start) begin
            flip <= top[N-1];
            bits <= short ? size[Q-1:0] << (Q - SHORT) : middle ? size[Q-1:0] << (Q - MIDDLE) : size[Q-1:0];
            rest <= ahead;
            left <= short ? SHORT / STEP : middle ? MIDDLE / STEP : Q / STEP;
        end else if (busy) begin
            rest <= next_rest;
            bits <= next_bits;
            left <= left - 6'd1;
        end
    end
endmodule
