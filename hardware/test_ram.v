// A RAM chip (simulation only), LPDDR4 with its two lanes. chip/ram.py explains the numbers. To
// save room it only has WORDS words, from the address BASE on.
`timescale 1ns / 1ps
module test_ram #(
    parameter ROW = 16, MHZ = 40, WAIT = 4, EVERY = 156, REST = 12, WORDS = 262144,
    parameter [31:0] BASE = 0
) (
    input  wire         clk, reset, ask, write, mine, half,
    input  wire [30:2]  at,
    input  wire [31:0]  data,
    output reg          ready, answer, answer_mine,
    output reg  [511:0] in
);
    localparam SPEED = 6400, COST = ROW * MHZ, MOST = 2 * COST + SPEED;    // parts of a byte
    reg [31:0] words [0:WORDS-1];
    reg [511:0] rows [0:1023];             // answers on their way
    reg         whose [0:1023];
    integer     when [0:1023];
    integer now, may_0, may_1, first, last, place, k;
    always @(negedge clk)
        if (reset) begin
            {now, may_0, may_1, first, last} = {32'd0, MOST, MOST, 32'd0, 32'd0};
            {ready, answer} = 2'b00;
        end else begin
            now = now + 1;
            ready = now % EVERY >= REST && may_0 >= COST && may_1 >= COST;
            answer = first != last && when[first % 1024] == now;
            in = {512{1'bx}};
            answer_mine = 1'bx;
            if (answer) begin
                {in, answer_mine} = {rows[first % 1024], whose[first % 1024]};
                first = first + 1;
            end
            if (ask && ready) begin
                place = {1'b0, at, 2'b00} - BASE;
                place = place / 4;
                if (place < 0 || place >= WORDS) begin
                    $display("PROBLEM ram address %h", {at, 2'b00});
                    $finish;
                end
                if (write) words[place] = data;
                else begin
                    for (k = 0; k < ROW / 4; k = k + 1) rows[last % 1024][32*k +: 32] = words[place / (ROW / 4) * (ROW / 4) + k];
                    for (k = 0; k < ROW / 4; k = k + 1)     // half a row: the rest is not sent
                        if (half && k / (ROW / 8) != place / (ROW / 8) % 2) rows[last % 1024][32*k +: 32] = 32'bx;
                    whose[last % 1024] = mine;
                    when[last % 1024] = now + WAIT;
                    last = last + 1;
                end
                if (at[$clog2(ROW)]) may_1 = may_1 - (half ? COST / 2 : COST);      // rows take turns
                else may_0 = may_0 - (half ? COST / 2 : COST);
            end
            may_0 = may_0 + SPEED > MOST ? MOST : may_0 + SPEED;
            may_1 = may_1 + SPEED > MOST ? MOST : may_1 + SPEED;
        end
endmodule
