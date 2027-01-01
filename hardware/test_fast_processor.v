// Test bench (simulation only): runs many programs, one after another, on the fast processor
// or on PicoRV32. Both see the same memory at every address: only the last bits count. For the
// fast processor, addresses that begin with 0 are its own memory. The others answer after a
// random wait. It saves the memory after each program, so Python can compare them.
`timescale 1ns / 1ps
module test_fast_processor;
    parameter OURS = 1;
    parameter PROGRAMS = 1;
    parameter WORDS = 1024;                // memory for each program

    reg clk = 0, reset = 1;
    always #5 clk = ~clk;
    wire stuck;
    reg [31:0] start [0:PROGRAMS*WORDS-1];
    reg [31:0] words [0:WORDS-1];
    integer i, seed = 1;

    generate
        if (OURS) begin : ours
            wire fetch, own_use, outside;
            wire [31:2] fetch_address, own_address;
            wire [3:0] own_write, outside_write;
            wire [31:0] own_out, outside_out, outside_address;
            reg [31:0] instruction, own_in, outside_in;
            reg done = 0;
            integer wait_left = 0;
            fast_processor dut (
                .clk(clk), .reset(reset), .stuck(stuck), .fetch(fetch), .fetch_address(fetch_address),
                .instruction(instruction), .own_use(own_use), .own_write(own_write),
                .own_address(own_address), .own_data_out(own_out), .own_data_in(own_in),
                .outside(outside), .outside_write(outside_write), .outside_address(outside_address),
                .outside_data_out(outside_out), .outside_done(done), .outside_data_in(outside_in)
            );
            wire [9:0] own_at = own_address[11:2], outside_at = outside_address[11:2];
            always @(posedge clk) begin
                if (fetch) instruction <= own_use && own_write != 0 && own_at == fetch_address[11:2]
                                          ? 32'bx : words[fetch_address[11:2]];
                if (own_use && own_write != 0 && own_address[31:28] != 0)
                    $display("PROBLEM: wrote outside data in its own memory");
                own_in <= 32'bx;           // only there for one tick, unless everybody waits
                if (own_use) begin
                    if (own_write == 0) own_in <= words[own_at];
                    for (i = 0; i < 4; i = i + 1)
                        if (own_write[i]) words[own_at][8*i +: 8] <= own_out[8*i +: 8];
                end
            end
            // Changing between two ticks, like the wires of a chip.
            always @(negedge clk) begin
                done = 0;
                outside_in = 32'bx;
                if (outside && !reset) begin
                    if (wait_left != 0) wait_left = wait_left - 1;
                    else begin
                        done = 1;
                        wait_left = $unsigned($random(seed)) % 4;
                        if (outside_write == 0) outside_in = words[outside_at];
                        for (i = 0; i < 4; i = i + 1)
                            if (outside_write[i]) words[outside_at][8*i +: 8] = outside_out[8*i +: 8];
                    end
                end
            end
        end else begin : pico
            wire valid;
            reg ready = 0;
            wire [31:0] address, data_out;
            wire [3:0] write_bytes;
            reg [31:0] data_in;
            picorv32 #(.ENABLE_COUNTERS(0), .ENABLE_COUNTERS64(0), .REGS_INIT_ZERO(1),
                       .ENABLE_FAST_MUL(1)) dut (
                .clk(clk), .resetn(!reset), .trap(stuck), .mem_valid(valid),
                .mem_ready(ready), .mem_addr(address), .mem_wdata(data_out),
                .mem_wstrb(write_bytes), .mem_rdata(data_in), .pcpi_wr(1'b0),
                .pcpi_rd(32'd0), .pcpi_wait(1'b0), .pcpi_ready(1'b0), .irq(32'd0)
            );
            always @(posedge clk) begin
                ready <= valid && !ready;
                data_in <= words[address[11:2]];
                if (valid && !ready) for (i = 0; i < 4; i = i + 1)
                    if (write_bytes[i]) words[address[11:2]][8*i +: 8] <= data_out[8*i +: 8];
            end
        end
    endgenerate

    reg [1023:0] name;
    integer p, file, ticks;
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
