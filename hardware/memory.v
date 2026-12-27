// On-chip memory. It answers one tick after it is asked.
module memory #(
    parameter WIDTH = 32,                  // bits in one word
    parameter WORDS = 256,
    parameter FILE = ""                    // starting contents, if any
) (
    input  wire                     clk,
    input  wire                     enable,  // off = rest and save power
    input  wire                     write,
    input  wire [$clog2(WORDS)-1:0] address,
    input  wire [WIDTH-1:0]         data_in,
    output reg  [WIDTH-1:0]         data_out
);
    reg [WIDTH-1:0] words [0:WORDS-1];

    generate
        if (FILE != "") begin : fill
            initial $readmemh(FILE, words);
        end
    endgenerate

    always @(posedge clk) begin
        if (enable) begin
            if (write) words[address] <= data_in;
            else data_out <= words[address];
        end
    end
endmodule
