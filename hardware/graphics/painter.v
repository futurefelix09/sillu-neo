// The painters: they find the pixels inside each triangle and paint those that are
// nearer than what is already there. PAINTERS pixels next to each other are done in
// the same tick. A flat side with four corners is painted in one go, like a triangle with
// one more edge. While one triangle is painted, the next two are already prepared: one is
// at the first station (its edges), and one at the second (how depth and light change).
//
// Two things save time and energy. The painters hop over pixels next to a triangle, and
// every part that has nothing to do keeps its numbers, so its clock can be switched off.
module painter #(
    parameter integer WIDTH = 160, HEIGHT = 120, PAINTERS = 4, ADDRESS = 13, PICTURES = 4,
    parameter DOTS_FILE = "", COLOURS_FILE = ""
) (
    input  wire         clk, reset, start,  // start only when ready
    input  wire [167:0] corners,            // three times: light, depth, y, x
    input  wire [31:0]  fourth,             // y, x of a corner between the first two. A triangle
                                            // has none: then this is the second corner again
    // Red, green, blue. Or, if bit 31 is on, a picture is glued on: bit 26 = colour 0 is
    // see-through, 25:24 = which picture, then the corners' places on it (4 bits each).
    input  wire [31:0]  colour,
    output wire         ready, busy,
    output reg  [ADDRESS-1:0] read_address, // one address stands for PAINTERS pixels
    output wire               read,         // in this tick, for at least one painter:
    output wire [PAINTERS-1:0]    look,     // these need the old depth
    input  wire [16*PAINTERS-1:0] old_depth,  // one tick after read_address
    input  wire                   fresh,    // same tick: painted before in this picture
    output reg  [PAINTERS-1:0]    write,
    output reg                    fill,     // the first paint here: also save the background
    output reg  [ADDRESS-1:0]     write_address,
    output wire                   ask_row,  // one tick before a write with fill:
    output wire [9:0]             row,      // the row it is in
    output wire [32*PAINTERS-1:0] write_data, // depth, then 5+6+5 bits of colour
    input  wire        load_dot, load_colour,  // change the glued pictures, see pictures.v
    input  wire [15:0] load_address,
    input  wire [23:0] load_data
);
    localparam SIDE = $clog2(PAINTERS);     // these bits of x say which painter

    // ---- Preparing a triangle, first station ----

    reg signed [15:0] x0, y0, x1, y1, x2, y2, x3, y3;
    reg [15:0] d0, d1, d2;
    reg [7:0]  b0, b1, b2;
    reg [31:0] new_colour;
    reg [3:0]  step;
    wire       glued = new_colour[31];
    reg        preparing;

    // The box of pixels around the triangle, cut off at the edges of the screen.
    function signed [15:0] low(input signed [15:0] a, b);
        low = a < b ? a : b;
    endfunction
    function signed [15:0] high(input signed [15:0] a, b);
        high = a > b ? a : b;
    endfunction
    wire signed [15:0] low_x = low(low(x0, x1), low(x2, x3)), high_x = high(high(x0, x1), high(x2, x3));
    wire signed [15:0] low_y = low(low(y0, y1), low(y2, y3)), high_y = high(high(y0, y1), high(y2, y3));
    wire signed [11:0] box_l = low_x >>> 4, box_r = high_x >>> 4;
    wire signed [11:0] box_t = low_y >>> 4, box_b = high_y >>> 4;
    reg signed [11:0] left, right, top, bottom;
    wire signed [11:0] first = left >>> SIDE <<< SIDE;       // where the painters start
    wire signed [16:0] px = {first, 4'd8}, py = {top, 4'd8};  // the middle of that pixel

    wire signed [17:0] dx10 = x1 - x0, dy10 = y1 - y0, dx20 = x2 - x0, dy20 = y2 - y0;
    wire signed [17:0] dx21 = x2 - x1, dy21 = y2 - y1;
    wire signed [17:0] dx30 = x3 - x0, dy30 = y3 - y0, dx13 = x1 - x3, dy13 = y1 - y3;
    wire signed [17:0] dd10 = {2'b0, d1} - {2'b0, d0}, dd20 = {2'b0, d2} - {2'b0, d0};
    wire signed [17:0] db10 = {10'b0, b1} - {10'b0, b0}, db20 = {10'b0, b2} - {10'b0, b0};
    wire signed [17:0] fx0 = px - x0, fy0 = py - y0, fx1 = px - x1, fy1 = py - y1;
    wire signed [17:0] fx2 = px - x2, fy2 = py - y2, fx3 = px - x3, fy3 = py - y3;

    // For glued pictures: the place on the picture times the depth, for each corner.
    // 15 stands for 64 dots and the other numbers for 4 dots each.
    function [15:0] far(input [3:0] code, input [15:0] d);
        reg [19:0] sum;
        begin
            sum = ({4'b0, d & {16{code[0]}}} + {3'b0, d & {16{code[1]}}, 1'b0})
                + ({2'b0, d & {16{code[2]}}, 2'b0} + {1'b0, d & {16{code[3]}}, 3'b0});
            far = code == 15 ? d : sum[19:4];
        end
    endfunction
    reg [15:0] u0, u1, u2, v0, v1, v2;
    always @(posedge clk) if (preparing && glued) begin
        {u0, v0} <= {far(new_colour[3:0], d0), far(new_colour[7:4], d0)};
        {u1, v1} <= {far(new_colour[11:8], d1), far(new_colour[15:12], d1)};
        {u2, v2} <= {far(new_colour[19:16], d2), far(new_colour[23:20], d2)};
    end
    wire signed [17:0] du10 = {2'b0, u1} - {2'b0, u0}, du20 = {2'b0, u2} - {2'b0, u0};
    wire signed [17:0] dv10 = {2'b0, v1} - {2'b0, v0}, dv20 = {2'b0, v2} - {2'b0, v0};

    // The divisions start at step 7. They need the second station, so wait until it is free.
    wire       second_free;
    wire       start_first = preparing && step == 7 && second_free;
    wire       go_on = preparing && (step != 7 || second_free);
    wire       move_on = preparing && step == 15;

    // Two multipliers. Their products are ready two steps after the numbers go in.
    reg  signed [17:0] m1, m2, n1, n2;
    reg  signed [35:0] p1, p2;
    always @(posedge clk) if (go_on && step != 15) begin
        case (step)
            0:  begin m1 <= dx10; n1 <= dy20; m2 <= dx20; n2 <= dy10; end
            1:  begin m1 <= dd10; n1 <= dy20; m2 <= dd20; n2 <= dy10; end
            2:  begin m1 <= dd20; n1 <= dx10; m2 <= dd10; n2 <= dx20; end
            3:  begin m1 <= db10; n1 <= dy20; m2 <= db20; n2 <= dy10; end
            4:  begin m1 <= db20; n1 <= dx10; m2 <= db10; n2 <= dx20; end
            // The four edges: 0 to 3, 1 to 2, 2 to 0 and 3 to 1.
            5:  begin m1 <= dx30; n1 <= fy0;  m2 <= dy30; n2 <= fx0;  end
            6:  begin m1 <= dx21; n1 <= fy1;  m2 <= dy21; n2 <= fx1;  end
            7:  begin m1 <= -dx20; n1 <= fy2; m2 <= -dy20; n2 <= fx2; end
            8:  begin m1 <= dx13; n1 <= fy3;  m2 <= dy13; n2 <= fx3;  end
            9:  begin m1 <= du10; n1 <= dy20; m2 <= du20; n2 <= dy10; end
            10: begin m1 <= du20; n1 <= dx10; m2 <= du10; n2 <= dx20; end
            11: begin m1 <= dv10; n1 <= dy20; m2 <= dv20; n2 <= dy10; end
            default: begin m1 <= dv20; n1 <= dx10; m2 <= dv10; n2 <= dx20; end
        endcase
        p1 <= m1 * n1;
        p2 <= m2 * n2;
    end
    wire signed [35:0] minus = p1 - p2;
    reg  signed [35:0] area, top_1x, top_1y, top_2x, top_2y;

    // ---- Second station ----

    // The names that end in _2 belong to the triangle here.
    reg        finishing;                   // there is one. Its divisions have started
    reg [3:0]  last;                        // which step it is at
    reg [31:0] colour_2;
    reg signed [35:0] area_2, top_1x_2, top_1y_2, top_2x_2, top_2y_2;
    reg signed [17:0] fx_2, fy_2, dx30_2, dy30_2, dx20_2, dy20_2, dx21_2, dy21_2, dx13_2, dy13_2;
    reg [15:0] d_2, u_2, v_2;
    reg [7:0]  b_2;
    reg signed [11:0] left_2, right_2, top_2, bottom_2;
    wire       glued_2 = colour_2[31];

    // The four divisions happen at the same time. Glued pictures need four more.
    wire start_second = finishing && last == 1 && glued_2;
    wire [34:0] divide_by = start_first ? area[34:0] : area_2[34:0];
    // The dividers' answers: how much something changes per pixel, with 12 extra bits.
    // First for depth and light; then, for glued pictures, for the place on the picture.
    wire [51:0] change_1x, change_1y, change_2x, change_2y;
    wire [3:0] dividing;
    divide #(.N(52), .D(35), .Q(51), .STEP(3), .SHORT(21), .MIDDLE(27)) div_1x (.clk(clk), .reset(reset),
        .start(start_first || start_second), .top({start_first ? top_1x : top_1x_2, 16'b0}), .bottom(divide_by),
        .busy(dividing[0]), .answer(change_1x));
    divide #(.N(52), .D(35), .Q(51), .STEP(3), .SHORT(21), .MIDDLE(27)) div_1y (.clk(clk), .reset(reset),
        .start(start_first || start_second), .top({start_first ? top_1y : top_1y_2, 16'b0}), .bottom(divide_by),
        .busy(dividing[1]), .answer(change_1y));
    divide #(.N(52), .D(35), .Q(51), .STEP(3), .SHORT(21), .MIDDLE(27)) div_2x (.clk(clk), .reset(reset),
        .start(start_first || start_second), .top({start_first ? top_2x : top_2x_2, 16'b0}), .bottom(divide_by),
        .busy(dividing[2]), .answer(change_2x));
    divide #(.N(52), .D(35), .Q(51), .STEP(3), .SHORT(21), .MIDDLE(27)) div_2y (.clk(clk), .reset(reset),
        .start(start_first || start_second), .top({start_first ? top_2y : top_2y_2, 16'b0}), .bottom(divide_by),
        .busy(dividing[3]), .answer(change_2y));

    // An edge exactly through a pixel counts only if it is a top or left edge. A triangle's
    // fourth edge has no length. Then every pixel counts.
    function counts(input signed [17:0] dx, dy);
        counts = dy < 0 || (dy == 0 && dx >= 0);
    endfunction

    // Bits that do not fit in 32 cancel out for every pixel inside the triangle.
    // first0 to 3 can stay at the first station: the next triangle only gets to step 7, where
    // it would change them, when this one leaves the second.
    reg signed [35:0] first0, first1, first2, first3;
    reg signed [31:0] first_d, first_l, first_u, first_v;
    reg signed [31:0] depth_x, depth_y, light_x, light_y;

    wire paint_free;                        // the painters can take the next triangle
    wire hand_over = finishing && last == 8 && paint_free;
    assign second_free = !finishing || hand_over;
    assign ready = !preparing || move_on;

    // Two more multipliers, for the values at the first pixel.
    reg  signed [35:0] m3, m4, p3, p4;
    wire signed [35:0] plus = p3 + p4;
    // The shortest division takes 7 ticks. By then the other numbers have always arrived.
    wire waiting = (last == 0 || last == 4) && |dividing;
    always @(posedge clk) if (finishing && !waiting && last != 8) begin
        if (last == 0 || last == 4) {m3, m4} <= {change_1x[35:0], change_1y[35:0]};
        else {m3, m4} <= {change_2x[35:0], change_2y[35:0]};
        p3 <= m3 * fx_2;
        p4 <= m4 * fy_2;
    end

    always @(posedge clk) begin
        if (reset) finishing <= 0;
        else if (start_first) begin
            finishing <= 1;
            last <= 0;
        end else if (hand_over) finishing <= 0;
        else if (finishing && !waiting) begin
            // Steps 4 to 7 are only for glued pictures.
            if (last == 3 && !glued_2) last <= 8;
            else if (last != 8) last <= last + 4'd1;
            case (last)
                0: {depth_x, depth_y, light_x, light_y} <= {change_1x[31:0], change_1y[31:0],
                                                            change_2x[31:0], change_2y[31:0]};
                2: first_d <= {4'b0, d_2, 12'b0} + (plus >>> 4);
                3: first_l <= {12'b0, b_2, 12'b0} + (plus >>> 4);
                6: first_u <= {4'b0, u_2, 12'b0} + (plus >>> 4);
                7: first_v <= {4'b0, v_2, 12'b0} + (plus >>> 4);
            endcase
        end
        if (move_on) begin
            colour_2 <= new_colour;
            {left_2, right_2, top_2, bottom_2} <= {left, right, top, bottom};
            {dx30_2, dy30_2, dx20_2, dy20_2} <= {dx30, dy30, dx20, dy20};
            {dx21_2, dy21_2, dx13_2, dy13_2} <= {dx21, dy21, dx13, dy13};
            {fx_2, fy_2, d_2, b_2} <= {fx0, fy0, d0, b0};
            if (glued) begin
                {area_2, top_1x_2, top_1y_2, top_2x_2, top_2y_2} <= {area, top_1x, top_1y, top_2x, top_2y};
                {u_2, v_2} <= {u0, v0};
            end
        end
    end

    always @(posedge clk) begin
        if (reset) preparing <= 0;
        else if (start) begin
            {b2, d2, y2, x2, b1, d1, y1, x1, b0, d0, y0, x0} <= corners;
            {y3, x3} <= fourth;
            new_colour <= colour;
            step <= 0;
            preparing <= 1;
        end else if (move_on) preparing <= 0;
        else if (go_on) begin
            // Steps 11 to 14 are only for glued pictures.
            step <= step == 10 && !glued ? 4'd15 : step + 4'd1;
            case (step)
                0: begin
                    left   <= box_l < 0 ? 12'sd0 : box_l;
                    right  <= box_r > WIDTH - 1 ? WIDTH - 1 : box_r;
                    top    <= box_t < 0 ? 12'sd0 : box_t;
                    bottom <= box_b > HEIGHT - 1 ? HEIGHT - 1 : box_b;
                end
                2: begin
                    area <= minus;
                    // Stop if we see its back, or if it is not on the screen.
                    if (minus <= 0 || left > right || top > bottom) preparing <= 0;
                end
                3: top_1x <= minus;
                4: top_1y <= minus;
                5: top_2x <= minus;
                6: top_2y <= minus;
                7: first0 <= minus - (counts(dx30, dy30) ? 0 : 1);
                8: first1 <= minus - (counts(dx21, dy21) ? 0 : 1);
                9: first2 <= minus - (counts(-dx20, -dy20) ? 0 : 1);
                10: first3 <= minus - (counts(dx13, dy13) ? 0 : 1);
                11: top_1x <= minus;
                12: top_1y <= minus;
                13: top_2x <= minus;
                14: top_2y <= minus;
            endcase
        end
    end

    // ---- Painting it ----

    // "row" is the value at the start of the row, "now" at the first painter's pixel.
    // The other values say how much each changes per pixel to the right, and per row.
    reg signed [35:0] row0, row1, row2, row3, now0, now1, now2, now3;
    reg signed [31:0] row_d, row_l, now_d, now_l, right_d, right_l, below_d, below_l;
    reg signed [31:0] row_u, row_v, now_u, now_v, right_u, right_v, below_u, below_v;
    reg signed [21:0] right0, right1, right2, right3, below0, below1, below2, below3;
    reg [9:0]  x, y, x_first, x_last, y_last;
    reg [31:0] paint_colour;
    reg        painting;
    wire signed [35:0] next0 = row0 + below0, next1 = row1 + below1, next2 = row2 + below2,
                       next3 = row3 + below3;
    wire signed [31:0] next_d = row_d + below_d, next_l = row_l + below_l;
    wire signed [31:0] next_u = row_u + below_u, next_v = row_v + below_v;
    localparam ACROSS = WIDTH / PAINTERS;

    wire [PAINTERS-1:0] inside;
    wire any = |inside;
    // Where to go next? Along a row, each edge's value only rises or only falls. A rising
    // edge that is still negative HOP groups further on: nothing before that can be inside,
    // so hop there. A falling edge that is negative in the next group: the row is finished.
    // These sums are needed anyway, to go there. So looking ahead costs almost nothing.
    localparam HOP = 4;
    wire signed [35:0] near0 = now0 + (right0 <<< SIDE), far0 = now0 + (right0 <<< (SIDE + 2)),
                       near1 = now1 + (right1 <<< SIDE), far1 = now1 + (right1 <<< (SIDE + 2)),
                       near2 = now2 + (right2 <<< SIDE), far2 = now2 + (right2 <<< (SIDE + 2)),
                       near3 = now3 + (right3 <<< SIDE), far3 = now3 + (right3 <<< (SIDE + 2));
    // Both places are worked out before it is known which one is right, so nothing waits.
    wire signed [31:0] near_d = now_d + (right_d <<< SIDE), far_d = now_d + (right_d <<< (SIDE + 2)),
                       near_l = now_l + (right_l <<< SIDE), far_l = now_l + (right_l <<< (SIDE + 2)),
                       near_u = now_u + (right_u <<< SIDE), far_u = now_u + (right_u <<< (SIDE + 2)),
                       near_v = now_v + (right_v <<< SIDE), far_v = now_v + (right_v <<< (SIDE + 2));
    wire rises0 = right0 > 0, rises1 = right1 > 0, rises2 = right2 > 0, rises3 = right3 > 0;
    wire hop = (rises0 && far0[35]) || (rises1 && far1[35]) || (rises2 && far2[35])
             || (rises3 && far3[35]);
    wire row_done = x == x_last || (hop && x + HOP > x_last)
                    || (!rises0 && near0[35]) || (!rises1 && near1[35]) || (!rises2 && near2[35])
                    || (!rises3 && near3[35]);

    always @(posedge clk) begin
        if (reset) painting <= 0;
        else if (hand_over) begin
            painting <= 1;
            {row0, row1, row2, row3, row_d, row_l} <= {first0, first1, first2, first3, first_d, first_l};
            {now0, now1, now2, now3, now_d, now_l} <= {first0, first1, first2, first3, first_d, first_l};
            right0 <= -(dy30_2 <<< 4);
            right1 <= -(dy21_2 <<< 4);
            right2 <= dy20_2 <<< 4;
            right3 <= -(dy13_2 <<< 4);
            below0 <= dx30_2 <<< 4;
            below1 <= dx21_2 <<< 4;
            below2 <= -(dx20_2 <<< 4);
            below3 <= dx13_2 <<< 4;
            if (glued_2) {row_u, row_v, now_u, now_v} <= {2{first_u, first_v}};
            {right_d, below_d, right_l, below_l} <= {depth_x, depth_y, light_x, light_y};
            // These stay in the dividers until the next triangle needs them.
            if (glued_2) begin
                {right_u, below_u} <= {change_1x[31:0], change_1y[31:0]};
                {right_v, below_v} <= {change_2x[31:0], change_2y[31:0]};
            end
            paint_colour <= colour_2;
            x <= left_2 >> SIDE;
            x_first <= left_2 >> SIDE;
            x_last <= right_2 >> SIDE;
            y <= top_2;
            y_last <= bottom_2;
        end else if (painting) begin
            if (row_done) begin
                x <= x_first;
                y <= y + 10'd1;
                {row0, row1, row2, row3, row_d, row_l} <= {next0, next1, next2, next3, next_d, next_l};
                {now0, now1, now2, now3, now_d, now_l} <= {next0, next1, next2, next3, next_d, next_l};
                if (paint_colour[31]) {row_u, row_v, now_u, now_v} <= {2{next_u, next_v}};
                if (y == y_last) painting <= 0;
            end else begin
                x <= x + (hop ? HOP : 10'd1);
                {now0, now1, now2, now3} <= hop ? {far0, far1, far2, far3} : {near0, near1, near2, near3};
                now_d <= hop ? far_d : near_d;
                now_l <= hop ? far_l : near_l;
                if (paint_colour[31]) begin
                    now_u <= hop ? far_u : near_u;
                    now_v <= hop ? far_v : near_v;
                end
            end
        end
    end

    // Finding places on a picture takes a while, so everything else waits LATE ticks in a
    // queue. Only then is the old depth read. So a new group can still start in every tick.
    // A place in the queue only takes new numbers if there is a pixel to paint.
    localparam LATE = 9;
    wire [PAINTERS-1:0] paint;
    localparam XBITS = ACROSS > 1 ? $clog2(ACROSS) : 1, YBITS = $clog2(HEIGHT);
    reg [XBITS+YBITS-1:0] place_q [0:LATE+1];
    reg [31:0]        colour_q [0:LATE];
    reg [LATE+1:0]    any_q;
    function [ADDRESS-1:0] address(input [XBITS+YBITS-1:0] place);  // row * ACROSS + x
        integer i;
        begin
            address = place[XBITS-1:0];
            for (i = 0; i < 12; i = i + 1)
                if ((ACROSS >> i) & 1) address = address + (place[XBITS +: YBITS] << i);
        end
    endfunction
    integer q;
    // While nothing is painted and the queue is empty, the whole line of work sleeps.
    wire line_on = reset || painting || any_q != 0;
    // The painters' numbers do not walk through the queue. Each waits in one of LATE boxes, and
    // "spot" goes around them: when it is back, the time is over.
    reg [3:0]         spot;
    always @(posedge clk) if (line_on) spot <= reset || spot == LATE - 1 ? 4'd0 : spot + 4'd1;
    always @(posedge clk) if (line_on) begin
        any_q <= reset ? 0 : {any_q[LATE:0], painting && any};
        if (painting && any) begin
            place_q[0] <= {y[YBITS-1:0], x[XBITS-1:0]};
            colour_q[0] <= paint_colour;
        end
        for (q = 1; q < LATE + 2; q = q + 1) if (any_q[q-1]) place_q[q] <= place_q[q-1];
        for (q = 1; q < LATE + 1; q = q + 1) if (any_q[q-1]) colour_q[q] <= colour_q[q-1];
        if (any_q[LATE-2]) read_address <= address(place_q[LATE-2]);
        if (|paint) write_address <= address(place_q[LATE+1]);
    end
    assign read = any_q[LATE-1];

    // The first time that a group is painted in a picture, its other pixels get the
    // background. Until then the memory still holds an older picture there.
    reg stale;                              // one tick after "fresh"
    always @(posedge clk) begin
        if (any_q[LATE]) stale <= !fresh;
        fill <= stale && |paint;
    end
    assign ask_row = stale && |paint;
    assign row = place_q[LATE+1][XBITS +: YBITS];

    // The next triangle has to stay a little behind this one, because it may cover the
    // same pixels: they must be saved before they are read again.
    assign paint_free = !painting && !any_q[0] && !any_q[1];
    assign busy = preparing || finishing || painting || |any_q || |write;

    wire [24*PAINTERS-1:0] picture_colours;
    wire [PAINTERS-1:0]    stage_6, stage_7, stage_8;  // the painters that are inside, later
    wire [PAINTERS-1:0]    empty;
    // One such part is enough for 8 painters. More painters have several, next to each other.
    localparam EACH = PAINTERS > 8 ? 8 : PAINTERS;
    genvar g;
    generate
        for (g = 0; g < PAINTERS / EACH; g = g + 1) begin : glue
            wire signed [31:0] start_d = now_d + (g & 1 ? right_d <<< 3 : 32'sd0) + (g & 2 ? right_d <<< 4 : 32'sd0),
                               start_u = now_u + (g & 1 ? right_u <<< 3 : 32'sd0) + (g & 2 ? right_u <<< 4 : 32'sd0),
                               start_v = now_v + (g & 1 ? right_v <<< 3 : 32'sd0) + (g & 2 ? right_v <<< 4 : 32'sd0);
            pictures #(.PAINTERS(EACH), .PICTURES(PICTURES), .DOTS_FILE(DOTS_FILE),
                       .COLOURS_FILE(COLOURS_FILE)) part (
                .clk(clk), .reset(reset), .on(painting && |inside[EACH*g +: EACH] && paint_colour[31]), .lanes_6(stage_6[EACH*g +: EACH]),
                .lanes_7(stage_7[EACH*g +: EACH]), .lanes_8(stage_8[EACH*g +: EACH]),
                .now_d(start_d), .now_u(start_u), .now_v(start_v), .right_d(right_d),
                .right_u(right_u), .right_v(right_v), .number_8(colour_q[7][25:24]),
                .colours(picture_colours[24*EACH*g +: 24*EACH]), .empty(empty[EACH*g +: EACH]),
                .load_dot(load_dot), .load_colour(load_colour), .load_address(load_address), .load_data(load_data)
            );
        end
    endgenerate

    // The value at each painter: that of the pixel just before its group of 8 neighbours, plus 1
    // to 8 steps to the right. All painters share these numbers, so each needs only one addition.
    localparam PARTS = PAINTERS / EACH;
    wire [36*PARTS-1:0] from0, from1, from2, from3;
    wire [32*PARTS-1:0] from_d, from_l;
    wire [36*EACH-1:0]  steps0, steps1, steps2, steps3;
    wire [32*EACH-1:0]  steps_d, steps_l;
    // n times a number, 0 to 8, made of additions only. (7 = 8 - 1)
    function signed [35:0] steps(input signed [35:0] number, input [3:0] n);
        steps = n == 7 ? (number <<< 3) - number
              : (n[0] ? number : 36'sd0) + (n[1] ? number <<< 1 : 36'sd0) + (n[2] ? number <<< 2 : 36'sd0) + (n[3] ? number <<< 3 : 36'sd0);
    endfunction
    genvar p;
    generate
        for (p = 0; p < PARTS; p = p + 1) begin : begins
            wire [3:0] n = p;
            assign from0[36*p +: 36] = now0 + (steps(right0, n) <<< 3) - right0, from1[36*p +: 36] = now1 + (steps(right1, n) <<< 3) - right1,
                   from2[36*p +: 36] = now2 + (steps(right2, n) <<< 3) - right2, from3[36*p +: 36] = now3 + (steps(right3, n) <<< 3) - right3,
                   from_d[32*p +: 32] = now_d + (steps(right_d, n) <<< 3) - right_d, from_l[32*p +: 32] = now_l + (steps(right_l, n) <<< 3) - right_l;
        end
        for (p = 0; p < EACH; p = p + 1) begin : further
            wire [3:0] n = p + 1;
            assign steps0[36*p +: 36] = steps(right0, n), steps1[36*p +: 36] = steps(right1, n),
                   steps2[36*p +: 36] = steps(right2, n), steps3[36*p +: 36] = steps(right3, n),
                   steps_d[32*p +: 32] = steps(right_d, n), steps_l[32*p +: 32] = steps(right_l, n);
        end
    endgenerate

    wire [31:0] late_colour = colour_q[LATE];
    always @(posedge clk) if (line_on || |write) write <= reset ? {PAINTERS{1'b0}} : paint;
    genvar k;
    generate
        for (k = 0; k < PAINTERS; k = k + 1) begin : lane
            wire [LATE:0] stages;
            pixel #(.LATE(LATE)) one (
                .clk(clk), .awake(line_on), .spot(spot), .on(painting && !reset),
                .edge0(from0[36*(k/EACH) +: 36] + steps0[36*(k%EACH) +: 36]),
                .edge1(from1[36*(k/EACH) +: 36] + steps1[36*(k%EACH) +: 36]),
                .edge2(from2[36*(k/EACH) +: 36] + steps2[36*(k%EACH) +: 36]),
                .edge3(from3[36*(k/EACH) +: 36] + steps3[36*(k%EACH) +: 36]),
                .here_d(from_d[32*(k/EACH) +: 32] + steps_d[32*(k%EACH) +: 32]),
                .here_l(from_l[32*(k/EACH) +: 32] + steps_l[32*(k%EACH) +: 32]),
                .late_colour(late_colour[31] ? picture_colours[24*k +: 24] : late_colour[23:0]),
                .hole(late_colour[31] && late_colour[26] && empty[k]),
                .old_depth(old_depth[16*k +: 16]), .fresh(fresh), .inside(inside[k]), .data(write_data[32*k +: 32]),
                .paint(paint[k]), .stages(stages)
            );
            assign {stage_6[k], stage_7[k], stage_8[k]} = {stages[6], stages[7], stages[8]};
            assign look[k] = stages[LATE-1];
        end
    endgenerate
endmodule

// One painter, for one pixel.
module pixel #(
    parameter integer LATE = 9
) (
    input  wire               clk, on,
    input  wire               awake,        // there is work somewhere in the line
    input  wire [3:0]         spot,         // which box. It is back after LATE ticks
    input  wire signed [35:0] edge0, edge1, edge2, edge3,  // not negative: on the inner side
    input  wire signed [31:0] here_d, here_l,   // depth and light at this pixel
    input  wire [23:0]        late_colour,  // LATE + 1 ticks later than the rest
    input  wire               hole,         // so is this: nothing to paint here
    input  wire [15:0]        old_depth,    // and this
    input  wire               fresh,        // and this: old_depth is from this picture
    output wire               inside,
    output wire [LATE:0]      stages,       // was it inside, 1, 2, 3... ticks ago?
    output reg                paint,        // one tick after those
    output reg  [31:0]        data          // two ticks after those
);
    wire signed [19:0] whole_d = here_d >>> 12, whole_l = here_l >>> 12;
    assign inside = !edge0[35] && !edge1[35] && !edge2[35] && !edge3[35];

    // Multiplies with additions, so the real multipliers stay free for the AI part.
    function [15:0] times(input [7:0] a, b);
        times = (({8'b0, a & {8{b[0]}}}      + {7'b0, a & {8{b[1]}}, 1'b0})
               + ({6'b0, a & {8{b[2]}}, 2'b0} + {5'b0, a & {8{b[3]}}, 3'b0}))
              + (({4'b0, a & {8{b[4]}}, 4'b0} + {3'b0, a & {8{b[5]}}, 5'b0})
               + ({2'b0, a & {8{b[6]}}, 6'b0} + {1'b0, a & {8{b[7]}}, 7'b0}));
    endfunction
    function [7:0] by_255(input [15:0] n);  // n / 255, rounded down, without dividing
        reg [16:0] sum;
        begin
            sum = n + 1 + n[15:8];
            by_255 = sum[15:8];
        end
    endfunction

    reg [LATE:0] inside_q;
    reg [23:0] box [0:LATE-1];              // depth and light
    reg [15:0] near_1, near_2, red_2, green_2, blue_2;
    reg [7:0]  light_1;
    wire [7:0] r = by_255(red_2), g = by_255(green_2), b = by_255(blue_2);
    assign stages = inside_q;
    wire [15:0] near_0 = whole_d < 1 ? 16'd1 : whole_d > 65535 ? 16'd65535 : whole_d[15:0];
    wire [7:0]  light_0 = whole_l < 0 ? 8'd0 : whole_l > 255 ? 8'd255 : whole_l[7:0];
    always @(posedge clk) begin
        if (on && inside) box[spot] <= {near_0, light_0};
        if (inside_q[LATE-1]) {near_1, light_1} <= box[spot];
    end
    always @(posedge clk) if (awake) begin
        inside_q <= {inside_q[LATE-1:0], on && inside};
        paint <= inside_q[LATE] && (!fresh || near_1 > old_depth) && !hole;
        if (inside_q[LATE]) begin
            near_2 <= near_1;
            red_2 <= times(late_colour[23:16], light_1);
            green_2 <= times(late_colour[15:8], light_1);
            blue_2 <= times(late_colour[7:0], light_1);
        end
        if (paint) data <= {near_2, r[7:3], g[7:2], b[7:3]};
    end
endmodule
