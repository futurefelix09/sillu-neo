// Test bench (simulation only): runs many programs, one after another, on our
// processor or on PicoRV32. Memory answers after a random wait. It saves the
// memory after each program, so Python can compare the two processors.
`timescale 1ns / 1ps
module test_processor;
    parameter OURS = 1;
    parameter PROGRAMS = 1;
    parameter WORDS = 1024;                // memory for each program
    parameter MAX_WAIT = 3;                // memory waits for less than this

    reg clk = 0, reset = 1, ready = 0;
    always #5 clk = ~clk;
    wire stuck, valid;
    wire [31:0] address, data_out;
    wire [3:0] write_bytes;
    reg [31:0] data_in;

    generate
        if (OURS) begin : ours
            reg [1023:0] waves;
            initial if ($value$plusargs("waves=%s", waves)) begin
                $dumpfile(waves);
                $dumpvars(0, dut);
            end
            processor dut (
                .clk(clk), .reset(reset), .stuck(stuck), .valid(valid), .ready(ready),
                .address(address), .data_out(data_out), .write_bytes(write_bytes),
                .data_in(data_in)
            );  // fetching and data_address only repeat "address"
        end else begin : pico
            picorv32 #(.ENABLE_COUNTERS(0), .ENABLE_COUNTERS64(0), .REGS_INIT_ZERO(1)) dut (
                .clk(clk), .resetn(!reset), .trap(stuck), .mem_valid(valid),
                .mem_ready(ready), .mem_addr(address), .mem_wdata(data_out),
                .mem_wstrb(write_bytes), .mem_rdata(data_in), .pcpi_wr(1'b0),
                .pcpi_rd(32'd0), .pcpi_wait(1'b0), .pcpi_ready(1'b0), .irq(32'd0)
            );
        end
    endgenerate

    reg [31:0] start [0:PROGRAMS*WORDS-1];
    reg [31:0] words [0:WORDS-1];
    reg [1023:0] name;
    integer i, p, file, ticks, wait_left = 0, seed = 1;
    wire [31:0] word = address >> 2;

    always @(posedge clk) begin
        ready <= 1'b0;
        data_in <= 32'hxxxxxxxx;           // only valid together with "ready"
        if (!reset && valid && !ready) begin
            if (wait_left != 0) wait_left = wait_left - 1;
            else begin
                ready <= 1'b1;
                wait_left = $unsigned($random(seed)) % MAX_WAIT;
                if (word < WORDS) begin
                    if (write_bytes == 0) data_in <= words[word];
                    for (i = 0; i < 4; i = i + 1)
                        if (write_bytes[i]) words[word][8*i +: 8] <= data_out[8*i +: 8];
                end
            end
        end
    end

    initial begin
        if ($value$plusargs("programs=%s", name)) $readmemh(name, start);
        if ($value$plusargs("answer=%s", name)) file = $fopen(name, "w");
        for (p = 0; p < PROGRAMS; p = p + 1) begin
            reset = 1;
            repeat (3) @(negedge clk);
            for (ticks = 0; ticks < WORDS; ticks = ticks + 1) words[ticks] = start[p*WORDS + ticks];
            reset = 0;
            ticks = 0;
            while (stuck !== 1'b1 && ticks < 30000) begin
                @(negedge clk);
                ticks = ticks + 1;
            end
            $display("PROGRAM %0d stuck=%b ticks=%0d", p, stuck, ticks);
            for (ticks = 0; ticks < WORDS; ticks = ticks + 1) $fdisplay(file, "%h", words[ticks]);
        end
        $fclose(file);
        $finish;
    end
endmodule
