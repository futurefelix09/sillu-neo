// Reads a flash chip: a small, cheap chip outside that keeps its contents without power, and
// that can hold many games. It has a clock and four wires for bits. We say "read fast" (6C) and
// an address of 32 bits over the first wire, one bit at a time, and wait 8 bits. Then the bytes
// come over all four wires (quad SPI), as long as we want.
//
// One step of its clock takes two beats, so 4 bits come in two beats. The next word is already
// fetched while the last one is used, and if nobody takes it, the flash chip's clock stands still.
module flash #(
    parameter integer SLOW = 1             // ticks in a beat
) (
    input  wire        clk, reset,
    input  wire        beat,               // 40 million times each second
    input  wire        go,                 // start to read at this address
    input  wire [31:0] address,
    input  wire        take,               // the word has been read
    output reg  [31:0] word,               // the first byte is the lowest
    output reg         ready,
    output reg         select,             // 0 = the flash chip listens
    output reg         bit_clock, bit_out,
    output wire        talk,               // we use the first wire. Later the flash chip does
    input  wire [3:0]  bits_in
);
    reg        rest;                       // select has to be 1 for at least a whole beat
    reg        on, begun;                  // begun: the question has been sent
    reg [39:0] bits;
    reg [5:0]  left;
    assign talk = !begun && left > 8;
    always @(posedge clk)
        if (reset) begin
            {on, begun, ready, bit_clock, bit_out, left, rest} <= 0;
            select <= 1;
        end else if (go) begin             // select is 1 for a moment, to end the last question
            {begun, ready, bit_clock} <= 0;
            on <= 1;
            rest <= SLOW > 1;
            select <= 1;
            bits <= {8'h6C, address};
            left <= 48;
        end else begin
            if (take) ready <= 0;
            if (!beat || rest) rest <= rest && !beat;
            else if (on && select) begin
                select <= 0;
                bit_out <= bits[39];
            end else if (left != 0) begin
                bit_clock <= !bit_clock;
                if (bit_clock) begin       // the bits that came are still there now
                    bits <= begun ? {bits[35:0], bits_in} : {bits[38:0], 1'b0};
                    bit_out <= bits[38] && !begun;
                    left <= left - 6'd1;
                end
            end else if (on && (!begun || !ready)) begin
                if (begun) begin
                    word <= {bits[7:0], bits[15:8], bits[23:16], bits[31:24]};
                    ready <= 1;
                end
                begun <= 1;
                left <= 8;
            end
        end
endmodule
