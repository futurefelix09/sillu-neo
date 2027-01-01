// Shows the picture on a normal monitor: 800x600 dots, 60 times each second. For that the
// clock has to be 40 MHz, and then each dot takes exactly one tick. If the chip's clock is
// faster, "beat" is on in every 10th tick, for example. The picture is made 2, 4
// or 8 times bigger and stands in the middle, with a black border.
//
// The picture memory has room for only one picture. So the chip must not draw while the
// monitor shows it, or we would see half a picture. A monitor rests after each picture, and
// the border below and above needs nothing from memory either. Together that is a break of
// 148 lines, or 156,288 ticks. "may_draw" is on in the first half of it, so a drawing always
// has at least 78,144 ticks. If one still takes too long, the missing pixels are black, and
// "late" remembers it.
//
// There is one drawing in each break. More would only cost power: nobody would see them.
//
// If the picture memory keeps two pictures (see graphics.v), none of this matters: one is shown
// while the next is drawn. They change places in the break, when "rests" is on.
module screen #(
    parameter integer WIDTH = 320, HEIGHT = 240, PAINTERS = 8, ADDRESS = 14,
    // Dots that can be seen, then a pause, a signal "next line", and a pause. The same for lines.
    parameter integer SEEN_X = 800, FRONT_X = 40, SYNC_X = 128, BACK_X = 88,
    parameter integer SEEN_Y = 600, FRONT_Y = 1, SYNC_Y = 4, BACK_Y = 23
) (
    input  wire clk, reset, on,
    input  wire beat, first,                   // 40 million times each second; one tick after a beat
    output wire reading,                       // the last answer must stay where it is
    output wire may_draw, rests,
    input  wire drawing_starts,

    // A group of pixels next to each other. The answer comes one tick later.
    output wire                   ask,         // for one tick
    output reg  [ADDRESS-1:0]     ask_at,
    output reg  [9:0]             ask_row,
    input  wire                   can_read,    // together with "ask"
    input  wire [16*PAINTERS-1:0] pixels,
    input  wire                   fresh,       // these were painted. If not, they are background
    input  wire [15:0]            background,
    input  wire                   has_picture, // something has been drawn since the start
    output reg                    late,

    // To the monitor. The colour has 5 bits red, 6 green and 5 blue.
    output reg  [15:0] colour,
    output reg         next_line, next_picture, seen
);
    // A picture can also fill the whole screen. Then a line begins before the last one ends.
    localparam SCALE = WIDTH * 8 + 8 <= SEEN_X && HEIGHT * 8 + 8 <= SEEN_Y ? 8
                     : WIDTH * 4 + 8 <= SEEN_X && HEIGHT * 4 + 8 <= SEEN_Y ? 4
                     : WIDTH * 2 + 8 <= SEEN_X && HEIGHT * 2 + 8 <= SEEN_Y ? 2 : 1;
    localparam ACROSS = WIDTH / PAINTERS;      // groups in a row
    localparam ALL_X = SEEN_X + FRONT_X + SYNC_X + BACK_X, ALL_Y = SEEN_Y + FRONT_Y + SYNC_Y + BACK_Y;
    localparam LEFT = (SEEN_X - WIDTH * SCALE) / 2, TOP = (SEEN_Y - HEIGHT * SCALE) / 2;
    localparam BOTTOM = TOP + HEIGHT * SCALE, HALF = (ALL_Y - HEIGHT * SCALE) / 2;
    localparam EARLY = LEFT <= 4, BEGIN = (LEFT + ALL_X - 4) % ALL_X;

    reg [10:0] x;
    reg [9:0]  y;
    reg        in_rows;                        // this line shows a part of the picture
    reg [2:0]  again;                          // each row is shown SCALE times
    reg [9:0]  row;
    reg [ADDRESS-1:0] row_at, at;
    reg [9:0]  groups;                         // groups that this line still needs
    reg [8:0]  dot;                            // dots since the last group
    wire line_ends = x == ALL_X - 1;
    wire next_row = EARLY ? x == ALL_X - 9 : line_ends;
    reg  used;                                 // there was a drawing in this break
    reg  asking, asked;
    reg  was_on;                               // without a monitor all of this sleeps
    wire awake = reset || on || was_on;
    always @(posedge clk) if (awake) was_on <= reset || on;
    assign ask = asking && first;
    assign reading = asking || (asked && !beat);
    assign rests = y >= BOTTOM && y < BOTTOM + HALF;
    assign may_draw = !on || (rests && !used);

    always @(posedge clk) if (awake) used <= !reset && on && (drawing_starts || (used && !in_rows));
    always @(posedge clk) if (awake)
        if (reset || !on) begin
            {x, y, in_rows, again, row, row_at, groups, dot, asking} <= 0;
        end else if (beat) begin
            x <= line_ends ? 11'd0 : x + 11'd1;
            if (line_ends) y <= y == ALL_Y - 1 ? 10'd0 : y + 10'd1;
            if (next_row) begin
                again <= again == SCALE - 1 ? 3'd0 : again + 3'd1;
                if (again == SCALE - 1) begin
                    row <= row + 10'd1;
                    row_at <= row_at + ACROSS;
                end
                if (y == (TOP + ALL_Y - 1) % ALL_Y) begin
                    in_rows <= 1;
                    {again, row, row_at} <= 0;
                end
                if (y == BOTTOM - 1) in_rows <= 0;
            end

            // Four ticks before its first dot is needed, a group is asked for.
            asking <= groups != 0 && dot == 0;
            ask_at <= at;
            ask_row <= row;
            if (groups != 0) begin
                dot <= dot == PAINTERS * SCALE - 1 ? 9'd0 : dot + 9'd1;
                if (dot == 0) at <= at + 1'b1;
                if (dot == PAINTERS * SCALE - 1) groups <= groups - 10'd1;
            end
            if (x == BEGIN && in_rows) begin
                groups <= ACROSS;
                at <= row_at;
            end
        end

    // The dots of one group leave one by one, and black follows them.
    reg answered;
    reg [16*PAINTERS-1:0] hold;
    reg [2:0] held;
    always @(posedge clk) if (awake) begin
        if (ask) answered <= can_read && has_picture;
        if (beat) begin
            asked <= asking;
            held <= asked || held == SCALE - 1 ? 3'd0 : held + 3'd1;
            if (asked) hold <= !answered ? {16*PAINTERS{1'b0}} : fresh ? pixels : {PAINTERS{background}};
            else if (held == SCALE - 1) hold <= hold >> 16;
        end
        if (reset || !on) begin
            {asked, answered, late, hold, held} <= 0;
            {colour, next_line, next_picture, seen} <= 0;
        end else begin
            if (ask && has_picture && !can_read) late <= 1;
            if (beat) begin
                colour <= hold[15:0];
                seen <= x < SEEN_X && y < SEEN_Y;
                next_line <= x >= SEEN_X + FRONT_X && x < SEEN_X + FRONT_X + SYNC_X;
                next_picture <= y >= SEEN_Y + FRONT_Y && y < SEEN_Y + FRONT_Y + SYNC_Y;
            end
        end
    end
endmodule
