// Test bench (simulation only): fills the chip's memories, runs it, and saves
// the data memory afterwards. hardware/verilog.py uses this.
`timescale 1ns / 1ps
module test_chip;
    parameter N = 4;
    parameter MEMORY_BYTES = 1024;
    parameter PROGRAM_WORDS = 64;
    localparam WORDS = MEMORY_BYTES / N;

    reg clk = 0, reset = 1, start = 0, write_program = 0, write_data = 0;
    reg [31:0] address = 0, position = 0, limit = 0;
    reg [8*N-1:0] data_in = 0;
    wire running, done, error;
    wire [31:0] ticks;
    wire [8*N-1:0] data_out;

    chip `ifndef GATES #(.N(N), .MEMORY_BYTES(MEMORY_BYTES), .PROGRAM_WORDS(PROGRAM_WORDS)) `endif
    dut (
        .clk(clk), .reset(reset), .start(start), .position(position),
        .running(running), .done(done), .error(error), .ticks(ticks),
        .host_use_data(1'b1), .host_write_program(write_program), .host_write_data(write_data),
        .host_address(address), .host_data_in(data_in), .host_data_out(data_out)
    );
    always #5 clk = ~clk;

    reg [31:0] program_words [0:PROGRAM_WORDS-1];
    reg [8*N-1:0] data_words [0:WORDS-1];
    reg [1023:0] name;
    integer i, file;

    initial begin
        if ($value$plusargs("program=%s", name)) $readmemh(name, program_words);
        if ($value$plusargs("data=%s", name)) $readmemh(name, data_words);
        if (!$value$plusargs("position=%d", position)) position = 0;
        if (!$value$plusargs("limit=%d", limit)) limit = 1000000;
        if ($value$plusargs("waves=%s", name)) begin
            $dumpfile(name);
            $dumpvars(0, test_chip);
        end

        // Change inputs on the falling edge, so the chip sees them clearly.
        repeat (2) @(negedge clk);
        reset = 0;
        write_program = 1;
        for (i = 0; i < PROGRAM_WORDS; i = i + 1) begin
            address = i; data_in = program_words[i]; @(negedge clk);
        end
        write_program = 0;
        write_data = 1;
        for (i = 0; i < WORDS; i = i + 1) begin
            address = i; data_in = data_words[i]; @(negedge clk);
        end
        write_data = 0;

        start = 1; @(negedge clk);
        start = 0;
        while (done !== 1'b1 && ticks < limit) @(negedge clk);
        $display("RESULT done=%b error=%b ticks=%0d", done, error, ticks);

        if ($value$plusargs("answer=%s", name)) begin
            file = $fopen(name, "w");
            for (i = 0; i < WORDS; i = i + 1) begin
                address = i; @(negedge clk);
                $fdisplay(file, "%h", data_out);
            end
            $fclose(file);
        end
        $finish;
    end
endmodule
