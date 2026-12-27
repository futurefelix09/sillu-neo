// Serial port: sends and receives bytes over two wires, one bit at a time.
// Each byte is a 0, then 8 bits (lowest first), then a 1.
module serial #(
    parameter TICKS_PER_BIT = 32           // clock speed / bits per second
) (
    input  wire       clk,
    input  wire       reset,
    input  wire       wire_in,
    output wire       wire_out,

    input  wire       send,                // send this byte (ignored while busy)
    input  wire [7:0] send_byte,
    output wire       busy,

    input  wire       take,                // the received byte has been read
    output reg  [7:0] received,
    output reg        ready,               // a received byte is waiting
    output reg        lost                 // a byte arrived before the last was read
);
    reg [9:0]  out_bits;
    reg [3:0]  out_left;
    reg [15:0] out_wait;
    assign busy = out_left != 0;
    assign wire_out = out_bits[0];

    always @(posedge clk) begin
        if (reset) begin
            out_bits <= 10'h3ff;
            out_left <= 4'd0;
            out_wait <= 16'd0;
        end else if (!busy) begin
            if (send) begin
                out_bits <= {1'b1, send_byte, 1'b0};
                out_left <= 4'd10;
                out_wait <= TICKS_PER_BIT - 1;
            end
        end else if (out_wait != 0) begin
            out_wait <= out_wait - 16'd1;
        end else begin
            out_bits <= {1'b1, out_bits[9:1]};
            out_left <= out_left - 4'd1;
            out_wait <= TICKS_PER_BIT - 1;
        end
    end

    reg [1:0]  in_safe;                    // two steps, to line up with our clock
    reg [7:0]  in_bits;
    reg [3:0]  in_left;
    reg [15:0] in_wait;
    wire in = in_safe[1];

    always @(posedge clk) begin
        in_safe <= {in_safe[0], wire_in};
        if (reset) begin
            in_safe <= 2'b11;
            in_left <= 4'd0;
            in_wait <= 16'd0;
            ready <= 1'b0;
            lost <= 1'b0;
        end else begin
            if (take) ready <= 1'b0;
            if (in_left == 0) begin
                if (!in) begin             // a byte is starting: go to its middle
                    in_left <= 4'd10;
                    in_wait <= TICKS_PER_BIT / 2 - 1;
                end
            end else if (in_wait != 0) begin
                in_wait <= in_wait - 16'd1;
            end else begin
                in_wait <= TICKS_PER_BIT - 1;
                in_left <= in_left - 4'd1;
                if (in_left == 10 && in)
                    in_left <= 4'd0;       // only noise, not a real byte
                else if (in_left == 1) begin
                    if (in) begin          // a proper end
                        received <= in_bits;
                        ready <= 1'b1;
                        if (ready && !take) lost <= 1'b1;
                    end
                end else
                    in_bits <= {in, in_bits[7:1]};
            end
        end
    end
endmodule
