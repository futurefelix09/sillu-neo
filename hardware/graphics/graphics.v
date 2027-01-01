// Sillu Neo's graphics part. It reads a list of drawing commands from its memory
// and makes the picture by itself. hardware/graphics/__init__.py writes such lists.
//
//   0  stop
//   1  clear:     top colour, bottom colour. If bits 25:16 of the command are a row and not 0,
//      it stops there, and "ground" has to follow
//   5  ground:    another background from that row down (again in bits 25:16): top colour, and
//      the colour that it would have HEIGHT rows further down
//   2  draw:      corners at, how many, triangles at, how many, 9 numbers to turn, 3 to place
//   3  triangle:  one flat triangle: three corners (y, x), depths and lights, colour
//   6  draw, turned like the shape before: the same without the 9 numbers. If there was no
//      shape before it in this list, the drawing ends here
//   7  sprite:    a square piece of a picture, in front of everything, such as a letter:
//      place (y, x), then size and which of the 8 x 8 pieces. Bits 31:24 of the command
//      say which picture, as in a colour
//
// The triangles in the memory are two words each: the numbers of the corners, then the
// colour. Bits 31:27 of the first word make it a flat side with four corners: so much
// further than the second corner is a fourth one, which belongs between the first two.
//
// Instead of a colour, a triangle can have a picture glued on (see painter.v).
//
// Clearing does not paint anything. Every group of pixels has a stamp: the number of the
// picture in which it was last painted. If that is an older picture, the group simply
// counts as background, and "fades" knows the background of each row. The numbers start
// again after a while, so an old stamp could look new. To prevent that, each clearing also
// wipes the stamps of one column of groups. That is enough: there are as many numbers as
// columns, so every column is wiped before any number comes back.
//
// While it draws, others may already write the next list of commands somewhere else in the
// same memory: writing and reading each have their own door. So nobody has to wait.
module graphics #(
    parameter integer WIDTH = 160, HEIGHT = 120,
    parameter integer PAINTERS = 4,        // 1, 2, 4, 8, 16 or 32. WIDTH must be a multiple of it
    parameter integer WORDS = 4096,        // memory for commands and shapes, 32 bits each
    parameter integer CORNERS = 512,       // most corners in one shape. A power of 2
    parameter integer LIGHT_X = 0, LIGHT_Y = 0, LIGHT_Z = 16384,
    parameter integer KEPT = 1,            // 2: keep the last picture while the next is drawn
    parameter integer PICTURES = 4,        // room for pictures to glue onto triangles
    parameter FILE = "",                   // starting contents of the memory, if any
    parameter DOTS_FILE = "", COLOURS_FILE = ""  // the pictures
) (
    input  wire        clk, reset, start,
    input  wire [15:0] start_at,           // with start: where the list of commands begins
    output reg         done,
    input  wire        load,               // write a word. This is always possible
    input  wire        read,               // only while it is not drawing
    input  wire [15:0] load_address,
    input  wire [31:0] load_data,
    output wire [31:0] loaded,             // with read: this word, one tick later
    input  wire        look,
    input  wire [19:0] look_address,       // 10 bits for the row, 10 for the place in it
    output wire [31:0] look_pixel,         // depth and colour, one tick later
    // The screen reads a whole group of pixels. If it shows the side that we draw on, this
    // is only possible while nothing is drawn, and never together with "look".
    input  wire        show,
    input  wire        show_side,
    output reg         side,               // where the last picture is, or the one we draw now
    input  wire [15:0] show_at,
    input  wire [9:0]  show_row,
    output wire [16*PAINTERS-1:0] shown,
    output wire        shown_fresh,
    output wire [15:0] shown_background,
    // Change the pictures that can be glued onto triangles: one dot (4 bits) or one colour.
    input  wire        load_dot, load_colour
);
    localparam SIDE = $clog2(PAINTERS);
    localparam ACROSS = WIDTH / PAINTERS;
    localparam GROUPS = ACROSS * HEIGHT;   // pixels next to each other share an address
    localparam ADDRESS = $clog2(GROUPS);
    localparam STAMP = $clog2(ACROSS + 1), NEVER = ACROSS;

    // Nobody ever reads a place in the same tick in which it is written. The memories here
    // say so: the answer would be "x", unknown. So the tools do not add circuits for that
    // case, which would make the clock slower, and a simulator shows it if it happens.

    // Memory for commands and shapes. "ask" reads a few words in a row. The triangles have
    // their own way to ask, and they go first.
    reg [31:0] memory [0:WORDS-1];
    reg [31:0] word;
    reg [15:0] at, triangle_at;
    reg [1:0]  triangle_ask;
    reg [4:0]  to_ask, index;
    wire       ask_now = to_ask != 0 && triangle_ask == 0;
    reg        asked;
    assign loaded = word;
    wire [$clog2(WORDS)-1:0] word_at = done ? load_address[$clog2(WORDS)-1:0]
                                    : triangle_ask != 0 ? triangle_at[$clog2(WORDS)-1:0]
                                    : at[$clog2(WORDS)-1:0];
    generate
        if (FILE != "") begin : fill
            initial $readmemh(FILE, memory);
        end
    endgenerate
    always @(posedge clk) begin
        if (load) memory[load_address[$clog2(WORDS)-1:0]] <= load_data;
        if (done ? read : to_ask != 0 || triangle_ask != 0) begin
            word <= memory[word_at];
            if (load && load_address[$clog2(WORDS)-1:0] == word_at) word <= 32'bx;
        end
    end

    // The picture: 16 bits of depth and 16 bits of colour for each pixel. Every
    // painter has its own piece of memory, so they never wait for each other.
    // Depth and colour are apart, because the painters only look at the depth.
    wire [ADDRESS-1:0]     paint_read, paint_at;
    wire [PAINTERS-1:0]    paint_write, paint_look;
    wire                   paint_reads, paint_fill, paint_ask_row;
    wire [9:0]             paint_row;
    wire [32*PAINTERS-1:0] paint_data, group;
    wire [16*PAINTERS-1:0] group_depth;
    reg                    clearing, sweeping;
    reg  [ADDRESS-1:0]     clear_at;
    reg  [9:0]             clear_row;
    wire [15:0]            clear_colour;

    wire [9:0] look_row = look_address[19:10];
    function [ADDRESS-1:0] row_start(input [9:0] row);  // row * ACROSS, made of additions
        integer i;
        begin
            row_start = 0;
            for (i = 0; i < 12; i = i + 1)
                if ((ACROSS >> i) & 1) row_start = row_start + (row << i);
        end
    endfunction
    wire [ADDRESS-1:0] read_at = !done ? paint_read : row_start(look_row) + (look_address[9:0] >> SIDE);
    reg [4:0] look_lane;
    always @(posedge clk) if (look) look_lane <= look_address[4:0] & (PAINTERS - 1);

    // Room for one picture, or for two: then a screen can show the last one ("show_side")
    // while the next is drawn on the other side. The depth is only needed while drawing, so
    // there is always one of it. "now" is the number of the picture on our side.
    reg  [STAMP-1:0] now, other_now;
    reg  turned;                           // this list already went to the other side
    wire wipe = clearing || sweeping;
    wire paints = paint_fill && |paint_write;
    wire [ADDRESS-1:0] stamp_at = wipe ? clear_at : paint_at;
    wire         fresh_on [0:1];           // for both sides, if there are two
    wire [15:0]  fade_on [0:1];
    wire [16*PAINTERS-1:0] pixels_on [0:1];
    wire          fresh = side ? fresh_on[1] : fresh_on[0];
    wire [15:0]   fade = side ? fade_on[1] : fade_on[0];
    wire [16*PAINTERS-1:0] our_pixels = side ? pixels_on[1] : pixels_on[0];
    genvar k, s;
    generate
        if (KEPT == 1) begin : nothing
            assign fresh_on[1] = 1'b0;
            assign fade_on[1] = 16'd0;
            assign pixels_on[1] = 0;
        end
        for (s = 0; s < KEPT; s = s + 1) begin : room
            wire ours = KEPT == 1 || side == s;
            wire shows = show && (KEPT == 1 || show_side == s) && (done || !ours);
            wire [ADDRESS-1:0] from = shows ? show_at[ADDRESS-1:0] : read_at;
            reg [STAMP-1:0] stamps [0:GROUPS-1];
            reg [STAMP-1:0] stamp;
            reg [15:0]      fades [0:HEIGHT-1];
            reg [15:0]      fade;
            wire stamps_it = sweeping || (ours && (clearing || paints));
            always @(posedge clk) begin
                if (stamps_it) stamps[stamp_at] <= wipe ? NEVER : now;
                if (shows || (ours && (done ? look : paint_reads))) begin
                    stamp <= stamps[from];
                    if (stamps_it && stamp_at == from) stamp <= {STAMP{1'bx}};
                end
                if (clearing && ours) fades[clear_row[$clog2(HEIGHT)-1:0]] <= clear_colour;
                if (shows || (ours && (done ? look : paint_ask_row)))
                    fade <= fades[shows ? show_row[$clog2(HEIGHT)-1:0] : done ? look_row[$clog2(HEIGHT)-1:0]
                                  : paint_row[$clog2(HEIGHT)-1:0]];
            end
            assign fresh_on[s] = stamp == (ours ? now : other_now);
            assign fade_on[s] = fade;
            for (k = 0; k < PAINTERS; k = k + 1) begin : lane
                reg [15:0] pixels [0:GROUPS-1];
                reg [15:0] pixel;
                wire save = ours && (paint_write[k] || paints);
                always @(posedge clk) begin
                    if (save) pixels[paint_at] <= paint_write[k] ? paint_data[32*k +: 16] : fade;
                    if (shows || (ours && done && bank[k].seen)) begin
                        pixel <= pixels[from];
                        if (save && paint_at == from) pixel <= 16'bx;
                    end
                end
                assign pixels_on[s][16*k +: 16] = pixel;
            end
        end
        for (k = 0; k < PAINTERS; k = k + 1) begin : bank
            reg [15:0] depths [0:GROUPS-1];
            reg [15:0] depth;
            wire seen = look && (look_address[4:0] & (PAINTERS - 1)) == k;
            wire save = paint_write[k] || paints;
            always @(posedge clk) begin
                if (save) depths[paint_at] <= paint_write[k] ? paint_data[32*k + 16 +: 16] : 16'd0;
                if (done ? seen : paint_look[k]) begin
                    depth <= depths[read_at];
                    if (save && paint_at == read_at) depth <= 16'bx;
                end
            end
            assign group[32*k +: 32] = {depth, our_pixels[16*k +: 16]};
            assign group_depth[16*k +: 16] = depth;
        end
    endgenerate
    wire shown_on = KEPT == 2 && show_side;
    assign shown = shown_on ? pixels_on[1] : pixels_on[0];
    assign shown_fresh = shown_on ? fresh_on[1] : fresh_on[0];
    assign shown_background = shown_on ? fade_on[1] : fade_on[0];
    assign look_pixel = fresh ? group[32*look_lane +: 32] : {16'd0, fade};

    // Corners that the mover has finished. This memory is a ring: the corners of the next
    // shape come behind those of this one, and the places of old corners are used again. The
    // four numbers count corners since the start. All places before "freed" are free. It is
    // also where the corners begin that the triangles need now, and "ends" is where they end.
    reg [9:0]  sent, finished, freed, ends;
    reg [9:0]  here;                       // how many of them are here
    reg        all_here;
    reg [2:0]  look_up;                    // 0 = free, 6 = all corners of a triangle are here
    reg [56:0] moved [0:CORNERS-1];
    reg [56:0] found;
    reg [8:0]  find;
    wire       mover_done;
    wire [56:0] mover_result;
    // The last shape can be done before all its corners are here, if it does not need them.
    // Then "finished" is still a little before "freed", and nothing of this shape is here.
    wire [9:0] ahead = finished - freed;
    wire       early = ahead > 512;
    // A triangle waits for a corner that is not here yet. (If its number is wrong and it
    // will never come, it only waits for the others.)
    wire look_on = look_up == 5 || {1'b0, find} < here || all_here;
    wire [$clog2(CORNERS)-1:0] find_at = freed[$clog2(CORNERS)-1:0] + find[$clog2(CORNERS)-1:0];
    always @(posedge clk) begin
        if (mover_done) moved[finished[$clog2(CORNERS)-1:0]] <= mover_result;
        if (look_up != 0 && look_up < 5 && look_on) begin
            found <= moved[find_at];
            if (mover_done && finished[$clog2(CORNERS)-1:0] == find_at) found <= 57'bx;
        end
    end

    // The glued pictures are far away on the chip, so new dots and colours travel one tick.
    reg        new_dot, new_colour;
    reg [15:0] new_address;
    reg [23:0] new_data;
    always @(posedge clk) begin
        {new_dot, new_colour} <= {load_dot, load_colour};
        if (load_dot || load_colour) {new_address, new_data} <= {load_address, load_data[23:0]};
    end

    localparam COMMAND = 0, CLEAR = 1, DRAW = 2, FLAT = 3, CLEARING = 4, MOVING = 5,
               WAITING = 6, ENDING = 7, RESTING = 8,
               SWEEPING = 9, SPRITE = 10;
    reg [3:0]   state;
    reg [15:0]  next_command, corner_at;
    reg [31:0]  command;
    wire [15:0] list = start ? start_at : next_command;
    reg [9:0]   to_send;                   // corners of this shape
    reg [143:0] turn;
    reg [59:0]  place;
    reg [95:0]  corner;
    reg         fetching, corner_ready;
    reg         same;                      // this shape is turned like the one before
    reg         turn_known;                // this list has said how to turn

    // The next shape: its triangles wait here, while its corners are already moved.
    reg         waits;
    reg [15:0]  next_triangle_at, next_triangles;
    reg [9:0]   next_ends;

    // A sprite is not turned or placed, so its numbers rest in "place".
    wire [15:0] sprite_x = place[15:0], sprite_y = place[31:16], sprite_size = place[53:38];
    wire [2:0]  sprite_column = place[34:32], sprite_line = place[37:35];
    wire [15:0] sprite_right = sprite_x + sprite_size, sprite_under = sprite_y + sprite_size;
    // Places on the picture: 2, 4, 6... and 15 for the far edge.
    wire [3:0]  dot_left = {sprite_column, 1'b0}, dot_top = {sprite_line, 1'b0};
    wire [3:0]  dot_right = &sprite_column ? 4'd15 : dot_left + 4'd2;
    wire [3:0]  dot_under = &sprite_line ? 4'd15 : dot_top + 4'd2;

    // Triangles pass three stations: fetch it, look up its corners, prepare and paint.
    reg [15:0]  to_fetch, to_launch;
    reg         fetched, fetching_triangle, triangle_asked, second_word;
    reg [35:0]  next_numbers;              // its corner numbers. A triangle has the second one twice
    reg [31:0]  next_colour, colour;
    reg [26:0]  numbers;
    reg [167:0] three;
    reg [31:0]  fourth;
    reg         usable;

    wire painter_ready, painter_busy, mover_ready;
    wire start_mover = corner_ready && mover_ready;
    wire launch = look_up == 6 && (painter_ready || !usable);
    wire start_painter = launch && usable;
    wire take = fetched && (look_up == 0 || launch);
    wire next_shape = waits && (to_launch == 0 || (launch && to_launch == 1));
    wire idle = to_launch == 0 && !waits && finished == sent;    // for other commands
    wire [9:0] kept = sent - freed;

    mover #(.WIDTH(WIDTH), .HEIGHT(HEIGHT), .LIGHT_X(LIGHT_X), .LIGHT_Y(LIGHT_Y), .LIGHT_Z(LIGHT_Z))
        the_mover (.clk(clk), .reset(reset), .start(start_mover), .corner(corner), .turn(turn),
                   .place(place), .ready(mover_ready), .done(mover_done), .result(mover_result));
    painter #(.WIDTH(WIDTH), .HEIGHT(HEIGHT), .PAINTERS(PAINTERS), .ADDRESS(ADDRESS),
              .PICTURES(PICTURES), .DOTS_FILE(DOTS_FILE), .COLOURS_FILE(COLOURS_FILE))
        the_painter (.clk(clk), .reset(reset), .start(start_painter), .corners(three), .fourth(fourth), .colour(colour),
                     .ready(painter_ready), .busy(painter_busy), .read_address(paint_read),
                     .read(paint_reads), .look(paint_look), .old_depth(group_depth), .fresh(fresh),
                     .write(paint_write), .fill(paint_fill), .write_address(paint_at),
                     .ask_row(paint_ask_row), .row(paint_row), .write_data(paint_data),
                     .load_dot(new_dot), .load_colour(new_colour), .load_address(new_address), .load_data(new_data));

    // The background fades from the top colour to the bottom colour, with additions only.
    reg [23:0] from, to;
    reg [9:0]  clear_rest;
    reg signed [17:0] fade_r, fade_g, fade_b;
    wire signed [9:0] diff_r = to[23:16] - from[23:16], diff_g = to[15:8] - from[15:8],
                      diff_b = to[7:0] - from[7:0];
    wire carry = clear_rest + 256 % HEIGHT >= HEIGHT;
    // One row's share of a difference: 256 / HEIGHT of it, made of additions.
    function signed [17:0] share(input signed [9:0] difference, input extra);
        integer i;
        begin
            share = extra ? difference : 10'sd0;
            for (i = 0; i < 9; i = i + 1)
                if (((256 / HEIGHT) >> i) & 1) share = share + (difference <<< i);
        end
    endfunction
    wire [7:0] back_r = from[23:16] + (fade_r >>> 8), back_g = from[15:8] + (fade_g >>> 8),
               back_b = from[7:0] + (fade_b >>> 8);
    assign clear_colour = {back_r[7:3], back_g[7:2], back_b[7:3]};

    // The first clearing of a list begins a new picture. That goes to the other side.
    wire turns = KEPT == 2 && !turned;
    wire [STAMP-1:0] old_now = turns ? other_now : now;
    wire [STAMP-1:0] new_now = old_now == ACROSS - 1 ? 0 : old_now + 1'b1;

    task ask(input [15:0] address, input [4:0] count);
        begin
            at <= address;
            to_ask <= count;
            index <= 0;
        end
    endtask

    task go_on;                            // read the next command
        begin
            ask(next_command, 1);
            next_command <= next_command + 16'd1;
            state <= COMMAND;
        end
    endtask

    // Without a list everything here sleeps.
    reg  [1:0] tail;
    wire awake = reset || start || !done || sweeping || tail != 0;
    always @(posedge clk) if (awake) tail <= reset ? 2'b11 : {tail[0], !done || sweeping};

    // The triangle that goes to the painters next. It is big, so it only gets a clock when a part
    // of it arrives.
    wire looks = !take && !launch && look_up != 0 && look_up != 6 && look_on;
    wire sprite_ready = state == SPRITE && !asked && index == 2;
    always @(posedge clk) if (looks && look_up > 1 && look_up < 5 || state == FLAT && asked || sprite_ready) begin
        if (state == FLAT && asked) case (index)
            0: three[31:0] <= word;
            1: three[87:56] <= word;
            2: three[143:112] <= word;
            3: {three[103:88], three[47:32]} <= word;
            4: {three[111:104], three[55:48], three[159:144]} <= word;
            5: three[167:160] <= word[7:0];
        endcase else if (sprite_ready)         // top left, bottom right, bottom left
            three <= {8'd255, 16'hFFFF, sprite_under, sprite_x,
                      8'd255, 16'hFFFF, sprite_under, sprite_right,
                      8'd255, 16'hFFFF, sprite_y, sprite_x};
        else three <= {found[55:0], three[167:56]};
    end
    always @(posedge clk) if (looks && look_up == 5 || state == FLAT && asked && index == 1 || sprite_ready)
        fourth <= state == FLAT ? word : sprite_ready ? {sprite_y, sprite_right} : found[31:0];

    always @(posedge clk) if (awake) begin
        asked <= ask_now;                  // "word" is right one tick after "at"
        if (ask_now) begin
            at <= at + 16'd1;
            to_ask <= to_ask - 5'd1;
        end
        if (asked) index <= index + 5'd1;
        if (mover_done) finished <= finished + 10'd1;
        if (start_mover) corner_ready <= 0;

        if (take) begin
            {numbers, find} <= next_numbers;
            colour <= next_colour;
            usable <= 1;
            look_up <= 1;
            fetched <= 0;
        end else if (launch) look_up <= 0;
        else if (look_up != 0 && look_up != 6 && look_on) begin
            {numbers, find} <= {9'b0, numbers};
            if (look_up != 1) usable <= usable && found[56];
            look_up <= look_up + 3'd1;
        end

        // Fetch the next triangle while this one is looked up.
        triangle_asked <= triangle_ask != 0;
        if (triangle_ask != 0) begin
            triangle_at <= triangle_at + 16'd1;
            triangle_ask <= triangle_ask - 2'd1;
        end
        if (triangle_asked) begin
            second_word <= !second_word;
            if (!second_word) next_numbers <= {word[17:9] + {4'b0, word[31:27]}, word[26:0]};
            else begin
                next_colour <= word;
                fetched <= 1;
                fetching_triangle <= 0;
            end
        end
        if (to_fetch != 0 && !fetching_triangle && (!fetched || take)) begin
            triangle_ask <= 2;
            to_fetch <= to_fetch - 16'd1;
            fetching_triangle <= 1;
        end
        if (launch) to_launch <= to_launch - 16'd1;
        if (next_shape) begin
            waits <= 0;
            triangle_at <= next_triangle_at;
            {to_fetch, to_launch} <= {2{next_triangles}};
            ends <= next_ends;
        end
        if (next_shape) freed <= ends;     // nobody needs the corners of the last shape now
        here <= early ? 10'd0 : ahead;
        all_here <= !early && ahead >= ends - freed;

        if (reset) begin
            state <= SWEEPING;             // wipe all stamps once
            sweeping <= 1;
            clear_at <= 0;
            {now, other_now, side, turned} <= 0;
            done <= 1;
            to_ask <= 0;
            look_up <= 0;
            {asked, clearing, corner_ready, fetching, fetched} <= 0;
            {triangle_ask, triangle_asked, second_word, fetching_triangle, waits} <= 0;
            {to_fetch, to_launch, sent, finished, freed, ends} <= 0;
        end else case (state)
            SWEEPING: begin                // if there is work already, it starts right after
                clear_at <= clear_at + 1'b1;
                if (start) done <= 0;
                next_command <= list;
                if (clear_at == GROUPS - 1) begin
                    sweeping <= 0;
                    state <= RESTING;
                end
            end

            RESTING: if (start || !done) begin
                done <= 0;
                next_command <= list + 16'd1;
                ask(list, 1);
                {turn_known, turned} <= 0;
                state <= COMMAND;
            end

            COMMAND: if (asked) begin
                command <= word;
                state <= WAITING;
                if (word[1:0] == 2 && (!word[2] || turn_known)) begin
                    ask(next_command, word[2] ? 7 : 16);
                    next_command <= next_command + (word[2] ? 16'd7 : 16'd16);
                    same <= word[2];
                    turn_known <= 1;
                    state <= DRAW;
                end
            end

            WAITING: if (idle)             // all shapes before this command are on their way
                case (command[1:0])
                    1: begin ask(next_command, 2);  next_command <= next_command + 16'd2;  state <= CLEAR; end
                    3: begin
                        ask(next_command, command[2] ? 2 : 7);
                        next_command <= next_command + (command[2] ? 16'd2 : 16'd7);
                        colour <= command;
                        state <= command[2] ? SPRITE : FLAT;
                    end
                    default: state <= ENDING;
                endcase

            CLEAR: if (asked) begin
                {from, to} <= {to, word[23:0]};
                if (index == 1) begin
                    {clear_rest, fade_r, fade_g, fade_b} <= 0;
                    clear_row <= command[2] ? command[25:16] : 10'd0;
                    state <= CLEARING;
                end
            end

            CLEARING: if (!clearing) begin
                if (!painter_busy) begin
                    clearing <= 1;
                    if (!command[2]) begin
                        now <= new_now;
                        clear_at <= new_now;
                    end
                    if (turns && !command[2]) begin
                        side <= !side;
                        other_now <= now;
                        turned <= 1;
                    end
                end
            end else begin                 // one row per tick
                clear_at <= clear_at + ACROSS;
                clear_row <= clear_row + 10'd1;
                clear_rest <= clear_rest + 256 % HEIGHT - (carry ? HEIGHT : 0);
                fade_r <= fade_r + share(diff_r, carry);
                fade_g <= fade_g + share(diff_g, carry);
                fade_b <= fade_b + share(diff_b, carry);
                if (clear_row == HEIGHT - 1 || (!command[2] && clear_row + 10'd1 == command[25:16])) begin
                    clearing <= 0;
                    go_on;
                end
            end

            FLAT: if (asked && index == 6) begin   // the corners: see "three" above
                colour <= word;
                usable <= 1;
                look_up <= 6;              // nothing to look up
                to_launch <= 1;
                go_on;
            end

            SPRITE: if (asked) begin
                if (index == 0) place[31:0] <= word;
                else place[53:32] <= {word[31:16], word[5:0]};
            end else if (index == 2) begin
                colour[23:0] <= {dot_under, dot_left, dot_under, dot_right, dot_top, dot_left};
                usable <= 1;
                look_up <= 6;
                to_launch <= 1;
                go_on;
            end

            DRAW: if (asked) begin
                case (index)
                    0: corner_at <= word[15:0];
                    1: begin to_send <= word[9:0];  next_ends <= sent + word[9:0]; end
                    2: next_triangle_at <= word[15:0];
                    3: next_triangles <= word[15:0];
                    default:
                        if (same || index > 12) place <= {word[19:0], place[59:20]};
                        else turn <= {word[15:0], turn[143:16]};
                endcase
                if (index == (same ? 6 : 15)) begin
                    waits <= 1;
                    state <= MOVING;
                end
            end

            MOVING: begin                  // fetch the next corner while this one is moved
                if (asked) begin
                    corner <= {word, corner[95:32]};
                    if (index == 2) begin
                        fetching <= 0;
                        corner_ready <= 1;
                    end
                end
                if (to_send != 0 && !fetching && (!corner_ready || start_mover)
                    && kept < CORNERS) begin
                    ask(corner_at, 3);
                    corner_at <= corner_at + 16'd3;
                    sent <= sent + 10'd1;
                    to_send <= to_send - 10'd1;
                    fetching <= 1;
                end
                // The last corner still uses the turn and place, but only until the numbers
                // of the next command arrive.
                if (to_send == 0 && !fetching && (!corner_ready || start_mover) && !waits) go_on;
            end

            ENDING: if (!painter_busy) begin
                done <= 1;
                state <= RESTING;
            end
        endcase
    end
endmodule
