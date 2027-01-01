// The way to the big RAM outside (see chip/ram.py). The processor and the AI engine share it.
//
// A question goes out on the wires and stays there until the RAM is ready for it. The answer
// comes much later, but new questions can go out before that. Each one says who asked
// ("mine" = the processor), and the RAM sends that back with the answer. Reading always gets a
// whole row. The processor keeps its last row, because the next word is often in it too.
//
// The processor goes first: it never has more than one question, and what it wrote is then
// always in the RAM before the AI engine looks.
module ram_desk #(
    parameter ROW = 16                     // bytes: 16 or 64
) (
    input  wire         clk, reset,
    // The processor. It writes one word, or waits until "here" is 1 and then reads "own_word".
    input  wire         own_write,
    input  wire         own_read,          // stays 1 until it has the word
    input  wire [30:2]  own_at,
    input  wire [31:0]  own_data,
    output wire         own_busy,          // it cannot write yet
    output wire         here,
    output wire [31:0]  own_word,
    // The AI engine asks for whole rows. The answers come back in the same order.
    input  wire         far_ask,
    input  wire [26:0]  far_at,
    input  wire         far_half, far_upper,       // only half of the row (it costs half), and which
    output wire         far_taken, far_answer,
    // The wires to the RAM.
    output reg          ram_ask, ram_write, ram_mine, ram_half,
    output reg  [30:2]  ram_at,
    output reg  [31:0]  ram_out,
    input  wire         ram_ready, ram_answer, ram_answer_mine,
    input  wire [8*ROW-1:0] ram_in
);
    localparam L = $clog2(ROW);
    reg          waits, waits_write, coming;       // a question of the processor
    reg  [30:2]  waits_at;
    reg  [31:0]  waits_data;
    reg  [8*ROW-1:0] row;                  // the last row it read
    reg  [30:L]  row_at;
    reg          known;
    assign here = known && row_at == own_at[30:L];
    assign own_word = row[32*own_at[L-1:2] +: 32];
    assign own_busy = waits;
    wire free = !ram_ask || ram_ready;
    assign far_taken = free && !waits && far_ask;
    assign far_answer = ram_answer && !ram_answer_mine;

    always @(posedge clk) begin
        if (own_write) begin
            {waits, waits_write} <= 2'b11;
            {waits_at, waits_data} <= {own_at, own_data};
            known <= 1'b0;                 // it may be in this row
        end else if (own_read && !here && !waits && !coming) begin
            {waits, waits_write, coming} <= 3'b101;
            waits_at <= own_at;
        end else if (free) waits <= 1'b0;
        if (free) begin
            ram_ask <= waits || far_ask;
            ram_mine <= waits;
            ram_half <= !waits && far_half;
            ram_write <= waits && waits_write;
            ram_at <= waits ? waits_at : {far_at, 4'd0} << (L - 4)  >> 2 | (far_half && far_upper ? ROW / 8 : 0);
            if (waits) ram_out <= waits_data;
        end
        if (ram_answer && ram_answer_mine) begin
            coming <= 1'b0;
            known <= 1'b1;
            row <= ram_in;
            row_at <= waits_at[30:L];
        end
        if (reset) {waits, coming, known, ram_ask} <= 4'd0;
    end
endmodule
