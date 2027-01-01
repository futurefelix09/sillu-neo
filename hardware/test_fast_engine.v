// Test bench (simulation only): fills the memory of the fast AI engine, runs it, and saves the
// memory afterwards. tests/test_fast_engine.py uses this.
`timescale 1ns / 1ps
module test_fast_engine;
    parameter MEMORY_BYTES = 1024, WEIGHT_BYTES = 1024, PROGRAM_WORDS = 64;
    parameter PROGRAM_FILE = "", WEIGHTS = "", TOGETHER = 4;
    parameter TEAMS = 1, MORE_TEAMS = 0;
    parameter HAS_RAM = 0, MHZ = 40, WAIT = 4, EVERY = 156, REST = 12, RAM_WORDS = 1;
    parameter [31:0] BASE = 0;
    localparam WORDS = TEAMS * MEMORY_BYTES / 4;

    reg clk = 0, reset = 1, start = 0, use_it = 0, write = 0;
    reg [31:0] address = 0, data_in = 0;
    wire running, done, error;
    wire [31:0] ticks, data_out;
    wire far_ask, far_taken, far_answer, ram_ask, ram_write, ram_mine, ram_half, far_half, far_upper, ram_ready, ram_answer, ram_answer_mine;
    wire [26:0] far_at;
    wire [30:2] ram_at;
    wire [31:0] ram_out;
    wire [511:0] ram_in;
    fast_engine #(.MEMORY_BYTES(MEMORY_BYTES), .WEIGHT_BYTES(WEIGHT_BYTES), .PROGRAM_WORDS(PROGRAM_WORDS),
                  .PROGRAM_FILE(PROGRAM_FILE), .TOGETHER(TOGETHER), .WEIGHTS(WEIGHTS), .HAS_RAM(HAS_RAM), .TEAMS(TEAMS)) dut (
        .clk(clk), .reset(reset), .start(start), .more_teams(MORE_TEAMS[1:0]), .running(running), .done(done), .error(error), .ticks(ticks),
        .host_use(use_it), .host_write(write), .host_address(address), .host_data_in(data_in),
        .host_data_out(data_out),
        .change_command(1'b0), .change_weight(1'b0), .change_address(32'd0), .change_data(32'd0),
        .far_ask(far_ask), .far_at(far_at), .far_half(far_half), .far_upper(far_upper), .far_taken(far_taken), .far_answer(far_answer), .far_row(ram_in[32*TOGETHER-1:0])
    );
    ram_desk #(.ROW(4 * TOGETHER)) desk (
        .clk(clk), .reset(reset), .own_write(1'b0), .own_read(1'b0), .own_at(29'd0), .own_data(32'd0),
        .own_busy(), .here(), .own_word(),
        .far_ask(far_ask), .far_at(far_at), .far_half(far_half), .far_upper(far_upper), .far_taken(far_taken), .far_answer(far_answer),
        .ram_ask(ram_ask), .ram_write(ram_write), .ram_mine(ram_mine), .ram_half(ram_half), .ram_at(ram_at), .ram_out(ram_out),
        .ram_ready(ram_ready), .ram_answer(ram_answer), .ram_answer_mine(ram_answer_mine), .ram_in(ram_in[32*TOGETHER-1:0])
    );
    test_ram #(.ROW(4 * TOGETHER), .MHZ(MHZ), .WAIT(WAIT), .EVERY(EVERY), .REST(REST), .WORDS(RAM_WORDS), .BASE(BASE)) ram (
        .clk(clk), .reset(!running), .ask(ram_ask), .write(ram_write), .mine(ram_mine), .half(ram_half), .at(ram_at), .data(ram_out),
        .ready(ram_ready), .answer(ram_answer), .answer_mine(ram_answer_mine), .in(ram_in)
    );
    always #5 clk = ~clk;

    reg [31:0] words [0:WORDS-1];
    reg [1023:0] name;
    integer i, file, turn, turns;
    initial begin
        if ($value$plusargs("data=%s", name)) $readmemh(name, words);
        if ($value$plusargs("ram=%s", name)) $readmemh(name, ram.words);
        if (!$value$plusargs("turns=%d", turns)) turns = 1;
        if ($value$plusargs("answer=%s", name)) file = $fopen(name, "w");
        repeat (2) @(negedge clk);
        reset = 0;
        for (turn = 0; turn < turns; turn = turn + 1) begin     // the same again, on what is there now
            if (turn == 0) for (i = 0; i < WORDS; i = i + 1) begin
                use_it = 1; write = 1; address = i; data_in = words[i]; @(negedge clk);
            end
            use_it = 0; write = 0;
            start = 1; @(negedge clk);
            start = 0;
            // Nobody may disturb the memory while the engine works.
            use_it = 1; write = 1; address = 1; data_in = 32'h55555555;
            while (done !== 1'b1 && ticks < 200000) @(negedge clk);
            $display("RESULT done=%b error=%b ticks=%0d", done, error, ticks);
            write = 0;
            for (i = 0; i < WORDS; i = i + 1) begin
                address = i; @(negedge clk);
                $fdisplay(file, "%h", data_out);
            end
        end
        $fclose(file);
        $finish;
    end
endmodule
