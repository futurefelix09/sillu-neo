// One calculator: multiplies two 8-bit numbers and adds the result to its total.
// It also passes its numbers on to the next calculators, one tick later.
module calculator (
    input  wire               clk,
    input  wire               reset,
    input  wire               step,        // work on this tick
    input  wire               pass,        // also pass the numbers on
    input  wire               clear,       // set the total to 0
    input  wire               set,         // set the total to set_value
    input  wire        [31:0] set_value,
    input  wire signed [7:0]  a_in,        // from the left
    input  wire signed [7:0]  b_in,        // from above
    input  wire               a_real_in,   // is it a real number, or empty?
    input  wire               b_real_in,
    output reg  signed [7:0]  a_out,       // to the right
    output reg  signed [7:0]  b_out,       // down
    output reg                a_real_out,
    output reg                b_real_out,
    output reg  signed [31:0] total
);
    // Anything times zero is zero, so skip the work and save power.
    wire useful = a_real_in && b_real_in && a_in != 0 && b_in != 0;
    wire signed [15:0] product = a_in * b_in;

    always @(posedge clk) begin
        if (reset || clear)
            total <= 32'sd0;
        else if (set)
            total <= set_value;
        else if (step && useful)
            total <= total + product;

        if (reset) begin
            a_real_out <= 1'b0;
            b_real_out <= 1'b0;
        end else if (pass) begin
            a_real_out <= a_real_in;
            b_real_out <= b_real_in;
        end
        if (pass) begin
            a_out <= a_in;
            b_out <= b_in;
        end
    end
endmodule
