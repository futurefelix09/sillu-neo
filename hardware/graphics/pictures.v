// Finds the colour of each pixel on a picture that is glued onto a triangle.
//
// Far away, one pixel covers more of the picture than nearby. The place on the picture
// times the depth does change evenly over the screen, and so does the depth. So the
// exact place needs a division. This is done at both ends of each group of pixels; in
// between, the place changes in even steps. It works like a factory line: a new group
// of PAINTERS pixels can start in every tick, and its colours are ready 10 ticks later.
module pictures #(
    parameter integer PAINTERS = 8,
    parameter integer PICTURES = 4,        // each has 64x64 dots with 16 colours
    parameter DOTS_FILE = "", COLOURS_FILE = ""
) (
    input  wire               clk, reset,
    input  wire               on,           // there is something to look up in this tick
    input  wire [PAINTERS-1:0] lanes_6, lanes_7, lanes_8,  // who needs it, 7, 8, 9 ticks later
    input  wire signed [31:0] now_d, now_u, now_v, right_d, right_u, right_v,
    input  wire [1:0]         number_8,     // which picture, 8 ticks later
    output wire [24*PAINTERS-1:0] colours,
    output reg  [PAINTERS-1:0]    empty,    // dot colour 0, which can be see-through
    // Change one dot, or one of the colours. Only while nothing is drawn.
    input  wire               load_dot, load_colour,
    input  wire [15:0]        load_address,
    input  wire [23:0]        load_data
);
    localparam SIDE = $clog2(PAINTERS), DOT = 14;

    wire signed [31:0] end_d = now_d + (right_d <<< SIDE), end_u = now_u + (right_u <<< SIDE),
                       end_v = now_v + (right_v <<< SIDE);
    function [15:0] near(input signed [31:0] n);
        near = n[31] || n[31:12] == 0 ? 16'd1 : n[31:28] != 0 ? 16'd65535 : n[27:12];
    endfunction

    // Four divisions at the same time: across and down, at the start and the end. Those
    // ends can be outside the triangle, so also a little outside the picture. Adding 4
    // keeps the answers positive. Ticks 1 and 2 prepare, 3 to 7 find three bits each.
    reg [15:0] by_start, by_end;
    reg signed [19:0] top [0:3];
    reg [8:0] on_q;                         // parts of the line without work keep still
    always @(posedge clk) if (reset || on || on_q != 0) on_q <= reset ? 9'd0 : {on_q[7:0], on};
    always @(posedge clk) if (on) begin
        by_start <= near(now_d);
        by_end   <= near(end_d);
        top[0] <= now_u >>> 12;
        top[1] <= end_u >>> 12;
        top[2] <= now_v >>> 12;
        top[3] <= end_v >>> 12;
    end
    wire [59:0] answers;
    genvar i, k;
    generate
        for (i = 0; i < 4; i = i + 1) begin : share
            quick_share one (.clk(clk), .on(on_q[5:0]), .top(top[i]), .bottom(i % 2 ? by_end : by_start),
                             .answer(answers[15*i +: 15]));
        end
    endgenerate
    wire [14:0] u0 = answers[14:0], u1 = answers[29:15], v0 = answers[44:30], v1 = answers[59:45];
    wire signed [15:0] change_u = {1'b0, u1} - {1'b0, u0}, change_v = {1'b0, v1} - {1'b0, v0};

    reg [1:0] number_9;
    always @(posedge clk) if (on_q[7]) number_9 <= number_8;
    generate
        for (k = 0; k < PAINTERS; k = k + 1) begin : lane
            // k steps to the right, made of additions only (tick 8).
            wire signed [18:0] far_u = (k & 1 ? change_u : 0) + (k & 2 ? change_u <<< 1 : 0)
                                     + (k & 4 ? change_u <<< 2 : 0);
            wire signed [18:0] far_v = (k & 1 ? change_v : 0) + (k & 2 ? change_v <<< 1 : 0)
                                     + (k & 4 ? change_v <<< 2 : 0);
            wire signed [18:0] here_u = $signed({4'b0, u0}) + (far_u >>> SIDE) - 19'sd16384;
            wire signed [18:0] here_v = $signed({4'b0, v0}) + (far_v >>> SIDE) - 19'sd16384;
            wire [5:0] dot_u = here_u < 0 ? 6'd0 : here_u > 4095 ? 6'd63 : here_u[11:6];
            wire [5:0] dot_v = here_v < 0 ? 6'd0 : here_v > 4095 ? 6'd63 : here_v[11:6];
            reg [11:0] place;
            always @(posedge clk) if (on_q[6] && lanes_6[k]) place <= {dot_v, dot_u};
        end

        // Two painters share a copy of the pictures: such a memory has two doors.
        for (k = 0; k < PAINTERS; k = k + 2) begin : copy
            reg [3:0] dots [0:PICTURES*4096-1];
            initial if (DOTS_FILE != "") $readmemh(DOTS_FILE, dots);
            reg [3:0] dot;
            // New dots come in through the first door.
            wire [DOT-1:0] at = load_dot ? load_address[DOT-1:0] : {number_8, lane[k].place};
            always @(posedge clk) if (load_dot || (on_q[7] && lanes_7[k])) begin
                dot <= dots[at];
                if (load_dot) begin
                    dots[at] <= load_data[3:0];
                    dot <= 4'bx;
                end
            end
            paint_box #(.PICTURES(PICTURES), .FILE(COLOURS_FILE)) box (
                .clk(clk), .on(on_q[8] && lanes_8[k]), .place({number_9, dot}), .colour(colours[24*k +: 24]),
                .load(load_colour), .load_at(load_address[5:0]), .load_data(load_data));
            always @(posedge clk) if (on_q[8]) empty[k] <= dot == 0;
            if (PAINTERS > 1) begin : second
                reg [3:0] dot;
                wire [DOT-1:0] at = {number_8, lane[k+1].place};
                // Reading a dot while it is written gives nothing useful. Saying so (with x)
                // allows one copy of the memory. Otherwise it would need two.
                always @(posedge clk) if (on_q[7] && lanes_7[k+1]) begin
                    dot <= dots[at];
                    if (load_dot && load_address[DOT-1:0] == at) dot <= 4'bx;
                end
                paint_box #(.PICTURES(PICTURES), .FILE(COLOURS_FILE)) box (
                    .clk(clk), .on(on_q[8] && lanes_8[k+1]), .place({number_9, dot}), .colour(colours[24*(k+1) +: 24]),
                    .load(load_colour), .load_at(load_address[5:0]), .load_data(load_data));
                always @(posedge clk) if (on_q[8]) empty[k+1] <= dot == 0;
            end
        end
    endgenerate
endmodule

// top / bottom + 4, with 12 bits after the point. Three bits of the answer per tick.
module quick_share (
    input  wire               clk,
    input  wire        [5:0]  on,           // which of its six steps have work
    input  wire signed [19:0] top,
    input  wire        [15:0] bottom,
    output wire        [14:0] answer       // 6 ticks later
);
    reg [18:0] rest [0:5];                 // always smaller than 8 x bottom
    reg [15:0] by [0:5];
    reg [17:0] by_3 [0:5];                 // and 3, 5 and 7 times that
    reg [18:0] by_5 [0:5], by_7 [0:5];
    reg [14:0] bits [0:5];
    reg [5:0]  full;                       // the answer is 8 or more
    assign answer = bits[5];
    wire signed [21:0] sum = top + $signed({4'b0, bottom, 2'b0});
    function [21:0] three(input [18:0] r, input [15:0] b, input [17:0] b3, input [18:0] b5, b7);  // {three bits, what is left}
        // All seven possible digits at the same time, like in divide.v.
        reg [19:0] m1, m2, m3, m4, m5, m6, m7;
        begin
            m1 = {1'b0, r} - {4'b0, b};
            m2 = {1'b0, r} - {3'b0, b, 1'b0};
            m3 = {1'b0, r} - {2'b0, b3};
            m4 = {1'b0, r} - {2'b0, b, 2'b0};
            m5 = {1'b0, r} - {1'b0, b5};
            m6 = {1'b0, r} - {1'b0, b3, 1'b0};
            m7 = {1'b0, r} - {1'b0, b7};
            three = !m4[19] ? (!m6[19] ? (!m7[19] ? {3'd7, m7[15:0], 3'b0} : {3'd6, m6[15:0], 3'b0})
                                       : (!m5[19] ? {3'd5, m5[15:0], 3'b0} : {3'd4, m4[15:0], 3'b0}))
                            : (!m2[19] ? (!m3[19] ? {3'd3, m3[15:0], 3'b0} : {3'd2, m2[15:0], 3'b0})
                                       : (!m1[19] ? {3'd1, m1[15:0], 3'b0} : {3'd0, r[15:0], 3'b0}));
        end
    endfunction
    integer s;
    always @(posedge clk) begin
        if (on[0]) begin
            rest[0] <= sum < 0 ? 19'd0 : sum[18:0];
            full[0] <= sum >= $signed({3'b0, bottom, 3'b0});
            bits[0] <= 0;
            by[0] <= bottom;
            by_3[0] <= {1'b0, bottom, 1'b0} + bottom;
            by_5[0] <= {1'b0, bottom, 2'b0} + bottom;
            by_7[0] <= {bottom, 3'b0} - bottom;
        end
        for (s = 1; s < 6; s = s + 1) if (on[s]) begin
            {bits[s][2:0], rest[s]} <= three(rest[s-1], by[s-1], by_3[s-1], by_5[s-1], by_7[s-1]);
            bits[s][14:3] <= bits[s-1][11:0];
            {by[s], by_3[s], by_5[s], by_7[s]} <= {by[s-1], by_3[s-1], by_5[s-1], by_7[s-1]};
            full[s] <= full[s-1];
            if (s == 5 && full[4]) bits[5] <= 15'h7fff;
        end
    end
endmodule

// The 16 colours of each picture.
module paint_box #(
    parameter integer PICTURES = 4,
    parameter FILE = ""
) (
    input  wire        clk, on,
    input  wire [5:0]  place,
    output reg  [23:0] colour,
    input  wire        load,
    input  wire [5:0]  load_at,
    input  wire [23:0] load_data
);
    (* ram_style = "distributed" *) reg [23:0] colours [0:PICTURES*16-1];
    initial if (FILE != "") $readmemh(FILE, colours);
    always @(posedge clk) begin
        if (load) colours[load_at] <= load_data;
        if (on) colour <= colours[place];
    end
endmodule
