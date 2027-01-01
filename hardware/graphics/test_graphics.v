// Test bench (simulation only): loads commands, draws one picture and saves it.
`timescale 1ns / 1ps
module test_graphics;
    parameter WIDTH = 160, HEIGHT = 120, WORDS = 4096, PAINTERS = 4;
    parameter KEPT = 1;
    parameter LIGHT_X = 0, LIGHT_Y = 0, LIGHT_Z = 0, PICTURES = 4;
    parameter DOTS_FILE = "", COLOURS_FILE = "";
    reg clk = 0, reset = 1, start = 0, load = 0, look = 0;
    reg [15:0] load_address = 0;
    reg [31:0] load_data = 0;
    reg [19:0] look_address = 0;
    wire [31:0] look_pixel;
    wire done;
    integer ticks = 0, i, file;
    reg [31:0] commands [0:WORDS-1];
    reg [1023:0] name;
    always #5 clk = ~clk;
    graphics
`ifndef GATES
        #(.WIDTH(WIDTH), .HEIGHT(HEIGHT), .WORDS(WORDS), .PAINTERS(PAINTERS), .KEPT(KEPT),
          .LIGHT_X(LIGHT_X), .LIGHT_Y(LIGHT_Y), .LIGHT_Z(LIGHT_Z), .PICTURES(PICTURES),
          .DOTS_FILE(DOTS_FILE), .COLOURS_FILE(COLOURS_FILE))
`endif
        dut (.clk(clk), .reset(reset), .start(start), .start_at(16'd0), .done(done), .load(load), .read(1'b0), .look(look),
             .load_address(load_address), .load_data(load_data), .loaded(),
             .look_address(look_address), .look_pixel(look_pixel),
             .show(1'b0), .show_side(1'b0), .side(), .show_at(16'd0), .show_row(10'd0), .shown(), .shown_fresh(), .shown_background(),
             .load_dot(1'b0), .load_colour(1'b0));
    initial begin
        if (!$value$plusargs("commands=%s", name)) $finish;
        $readmemh(name, commands);
        repeat (3) @(negedge clk);
        reset = 0;
        load = 1;
        for (i = 0; i < WORDS; i = i + 1) begin
            load_address = i;
            load_data = commands[i];
            @(negedge clk);
        end
        load = 0;
        repeat (WIDTH * HEIGHT / PAINTERS) @(negedge clk);  // it wipes its stamps first
        start = 1;
        @(negedge clk);
        start = 0;
        while (!done && ticks < 2000000) begin
            @(negedge clk);
            ticks = ticks + 1;
        end
        if (!$value$plusargs("result=%s", name)) $finish;
        file = $fopen(name, "w");
        for (i = 0; i < WIDTH * HEIGHT; i = i + 1) begin
            look = 1;
            look_address = (i / WIDTH) << 10 | i % WIDTH;
            @(negedge clk);
            $fdisplay(file, "%h", look_pixel);
        end
        $fclose(file);
        $display("%s ticks=%0d", done ? "FINISHED" : "STUCK", ticks);
        $finish;
    end
endmodule
