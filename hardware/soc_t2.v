// Sillu Neo, the system on a chip (for its two sizes see hardware/soc_t2.py): our processor, the AI engine, the graphics part,
// sound, memory, a serial port, a screen, and outside a flash chip with programs and a big RAM.
//
// The processor sees everything as addresses:
//   0x00000000  its own memory (its program)
//   0x10000000  the big RAM: one part of 256 MB of it, see 0xF0000000
//   0x20000000  the AI engine's inputs and answers. Behind those of team 0 are those of team 1...
//   0x30000000  AI engine: write = start, with so many more teams than one. Read = {error, done}
//   0x40000000  serial port: write = send a byte, read = the next byte
//   0x40000004  serial port: read = 1 if a byte was lost
//   0x50000000  graphics: drawing commands and shapes
//   0x60000000  graphics: write = start drawing the list of commands at this word,
//               read = 1 when the picture is finished
//   0x60000004  screen: read = 1 if there is one, and 2 more if a drawing was too late for it
//   0x70000000  graphics: the picture, one pixel per word (depth and colour). 1024 words
//               further is the next row
//   0x80000000  sound: write a note for one of the four voices (see sound.v)
//   0x90000000  flash chip: write = read from this address on, read = the next word
//   0xA0000000  time: ticks since the start. After 2^32 it begins again
//
// And to load another program, write only:
//   0xB0000000  the AI engine's commands
//   0xC0000000  the AI model's weights, and behind them the notebooks of the teams 1, 2 and 3
//   0xD0000000  dots of the pictures for triangles, one per word
//   0xE0000000  their colours
//   0xF0000000  which part of the big RAM is seen: 0 to 7
//
// If the answer is not there yet, the processor simply rests until it is. The AI engine
// and the graphics part each have their own memory, so they can work at the same time.
// The processor can also write new drawing commands during a drawing. So a program can
// use two lists that take turns: one is drawn while it writes the other. Starting the next
// drawing waits until the last one is finished, and so does looking at the picture.
//
// With a screen ("screen_on"), a drawing also waits until the screen does not show the picture
// (see screen.v). The program does not notice, except that there are 60 pictures per second.
// With KEPT = 2 it can draw at any time instead, if its list begins with CLEAR.
module soc_t2 #(
    parameter integer MEMORY_BYTES = 1024, // for the AI engine's inputs and answers
    parameter integer WEIGHT_BYTES = 1024, // and for the AI model's weights
    parameter integer TOGETHER = 4,        // 16: the AI engine has 64 multipliers instead of 16
    parameter integer TEAMS = 1,           // 4: it has four teams of 64, for four stories at once
    parameter integer COMMANDS = 64,       // room for the AI engine's program
    parameter integer RAM_MB = 0,          // megabytes in the RAM outside, up to 2048. 0: none
    parameter integer TICKS_PER_BIT = 32,
    parameter integer SLOW = 1,            // the clock's MHz / 40, for the screen, sound and flash chip
    parameter integer WIDTH = 160, HEIGHT = 120, PAINTERS = 8, WORDS = 1024, PICTURES = 4,
    parameter integer KEPT = 1,            // 2: one picture is shown while the next is drawn
    parameter integer OWN_WORDS = 256,     // the processor's own memory, 32 bits each
    parameter integer LIGHT_X = 0, LIGHT_Y = 0, LIGHT_Z = 16384,
    parameter integer SEEN_X = 800, FRONT_X = 40, SYNC_X = 128, BACK_X = 88,    // the monitor
    parameter integer SEEN_Y = 600, FRONT_Y = 1, SYNC_Y = 4, BACK_Y = 23,
    parameter FIRMWARE_FILE = "",          // the processor's program
    parameter PROGRAM_FILE = "",           // the AI engine's commands
    parameter WEIGHTS = "",                // files: this name, then 0, 1, 2... f and ".hex"
    parameter GRAPHICS_FILE = "",          // drawing commands and shapes
    parameter DOTS_FILE = "",              // pictures to glue onto triangles
    parameter COLOURS_FILE = ""
) (
    input  wire clk,
    input  wire reset,
    input  wire serial_in,
    output wire serial_out,
    output wire stuck,                     // the processor met a bad instruction

    input  wire        screen_on,          // a screen is connected
    output wire [15:0] screen_colour,
    output wire        screen_next_line, screen_next_picture, screen_seen,
    output wire        speaker,
    output wire        flash_select, flash_clock, flash_out, flash_talk,
    input  wire [3:0]  flash_in,

    // The RAM outside gives 16 bytes per tick to the light version (words 0 and 1), and 64 to the full one.
    output wire        ram_ask, ram_write, ram_mine, ram_half,
    output wire [30:2] ram_at,
    output wire [31:0] ram_out,
    input  wire        ram_ready, ram_answer, ram_answer_mine,
    input  wire [63:0] ram_in_0, ram_in_1, ram_in_2, ram_in_3, ram_in_4, ram_in_5, ram_in_6, ram_in_7
);
    wire        fetch, own_use;
    wire [31:2] fetch_address, own_address;
    wire [3:0]  own_write;
    wire [31:0] instruction, own_data_out, own_data_in;
    wire        outside, outside_done;
    wire [3:0]  outside_write;
    wire [31:0] outside_address, data_in;
    reg  [31:0] other_data;
    fast_processor manager (
        .clk(clk), .reset(reset), .stuck(stuck),
        .fetch(fetch), .fetch_address(fetch_address), .instruction(instruction),
        .own_use(own_use), .own_write(own_write), .own_address(own_address),
        .own_data_out(own_data_out), .own_data_in(own_data_in),
        .outside(outside), .outside_write(outside_write), .outside_address(outside_address),
        .outside_data_out(data_in), .outside_done(outside_done), .outside_data_in(other_data)
    );
    own_memory #(.WORDS(OWN_WORDS), .FILE(FIRMWARE_FILE)) own_memory (
        .clk(clk), .fetch(fetch), .fetch_address(fetch_address[$clog2(OWN_WORDS)+1:2]),
        .instruction(instruction), .use_data(own_use), .write(own_write),
        .address(own_address[$clog2(OWN_WORDS)+1:2]), .data_in(own_data_out), .data_out(own_data_in)
    );

    // A monitor, a loudspeaker and a flash chip cannot be faster only because this chip is. For
    // them there is a beat, 40 million times each second. "first" is on one tick after a beat.
    wire beat, first_tick;
    generate
        if (SLOW > 1) begin : beats
            reg [$clog2(SLOW)-1:0] count;
            reg now, before;
            always @(posedge clk) begin
                count <= reset || count == SLOW - 1 ? 0 : count + 1'b1;
                now <= reset || count == SLOW - 1;
                before <= now;
            end
            assign beat = now;
            assign first_tick = before;
        end else begin : every_tick
            assign beat = 1'b1;
            assign first_tick = 1'b1;
        end
    endgenerate

    // Everything else. The processor's requests come out of registers, so they have a whole
    // tick to travel to parts that are far away on the chip.
    wire ai_done, ai_running, error, busy, byte_ready, lost, drawing_done, flash_ready;
    wire may_draw, show, show_reads, screen_break, side, screen_waits;
    reg  show_side;
    reg  [1:0] more_teams;
    reg  start_ai, start_drawing, say;     // one tick later, to allow a faster clock
    wire [3:0] place = outside_address[31:28];
    wire serial_data = place == 4 && !outside_address[2];
    wire reading = outside_write == 4'b0000;
    wire about_screen = place == 6 && outside_address[2];
    wire for_drawing = (place == 5 && reading) || (place == 6 && !about_screen) || place == 7
                       || place == 13 || place == 14;
    reg  wants_drawing;                    // it waits for the screen
    wire ram_here, ram_busy;
    // What was started one tick ago is not busy yet, but it will be.
    wire not_yet = (serial_data && (reading ? !byte_ready : busy || say))
                   || (place == 3 && reading && (!ai_done || start_ai))
                   || ((place == 11 || place == 12) && (ai_running || start_ai))
                   || (for_drawing && (!drawing_done || start_drawing || wants_drawing))
                   || (place == 7 && show_reads)    // the screen looks at the picture right now
                   || (place == 1 && (reading ? !ram_here : ram_busy))
                   || (place == 9 && reading && !flash_ready);

    // Writing is done at once. Reading takes one tick more, or two from the memories of the
    // AI engine and the graphics part, or three from the picture, which is the biggest.
    reg  [1:0] waited;                     // ticks since the request was accepted
    wire first = outside && waited == 0 && !not_yet;
    wire write = first && outside_write == 4'b1111;  // whole 32-bit words only
    assign outside_done = reading ? waited == (place == 7 ? 3 : place == 2 || place == 5 ? 2 : 1)
                                  : !not_yet;
    always @(posedge clk)
        if (reset || !outside || outside_done) waited <= 0;
        else if (first || waited != 0) waited <= waited + 2'd1;

    reg [15:0] list_at;
    always @(posedge clk) begin
        if (write && place == 6) list_at <= data_in[15:0];
        start_ai <= !reset && write && place == 3;
        if (write && place == 3) more_teams <= data_in[1:0];
        wants_drawing <= !reset && !may_draw && (wants_drawing || (write && place == 6));
        start_drawing <= !reset && may_draw && (wants_drawing || (write && place == 6));
    end

    // New programs travel one tick more, because these memories are far away.
    reg         change_command, change_weight;
    reg  [25:0] change_address;
    reg  [31:0] change_data;
    always @(posedge clk) begin
        change_command <= !reset && write && place == 11;
        change_weight <= !reset && write && place == 12;
        if (write && (place == 11 || place == 12)) {change_address, change_data} <= {outside_address[27:2], data_in};
    end

    // The big RAM.
    wire [31:0]   ram_word;
    wire          far_ask, far_half, far_upper, far_taken, far_answer;
    wire [26:0]   far_at;
    wire [511:0]  ram_in = {ram_in_7, ram_in_6, ram_in_5, ram_in_4, ram_in_3, ram_in_2, ram_in_1, ram_in_0};
    generate
        if (RAM_MB > 0) begin : ram
            reg [2:0] part;
            always @(posedge clk)
                if (reset) part <= 3'd0;
                else if (write && place == 15) part <= data_in[2:0];
            ram_desk #(.ROW(4 * TOGETHER)) desk (
                .clk(clk), .reset(reset),
                .own_write(write && place == 1), .own_read(outside && place == 1 && reading && waited == 0),
                .own_at({part, outside_address[27:2]}), .own_data(data_in),
                .own_busy(ram_busy), .here(ram_here), .own_word(ram_word),
                .far_ask(far_ask), .far_at(far_at), .far_half(far_half), .far_upper(far_upper), .far_taken(far_taken), .far_answer(far_answer),
                .ram_ask(ram_ask), .ram_write(ram_write), .ram_mine(ram_mine), .ram_half(ram_half), .ram_at(ram_at), .ram_out(ram_out),
                .ram_ready(ram_ready), .ram_answer(ram_answer), .ram_answer_mine(ram_answer_mine),
                .ram_in(ram_in[32*TOGETHER-1:0])
            );
        end else begin : no_ram
            assign {ram_ask, ram_write, ram_mine, ram_half, ram_at, ram_out, far_taken, far_answer, ram_busy} = 0;
            assign ram_here = 1'b1;
            assign ram_word = 32'd0;
        end
    endgenerate

    wire [31:0] engine_data;
    fast_engine #(.MEMORY_BYTES(MEMORY_BYTES), .WEIGHT_BYTES(WEIGHT_BYTES), .PROGRAM_WORDS(COMMANDS),
                  .PROGRAM_FILE(PROGRAM_FILE), .TOGETHER(TOGETHER), .WEIGHTS(WEIGHTS), .HAS_RAM(RAM_MB > 0), .TEAMS(TEAMS)) engine (
        .clk(clk), .reset(reset), .start(start_ai), .more_teams(more_teams),
        .running(ai_running), .done(ai_done), .error(error), .ticks(),
        .host_use(first && place == 2 && (reading || write)), .host_write(!reading),
        .host_address({6'd0, outside_address[27:2]}), .host_data_in(data_in),
        .host_data_out(engine_data),
        .change_command(change_command), .change_weight(change_weight),
        .change_address({6'd0, change_address}), .change_data(change_data),
        .far_ask(far_ask), .far_at(far_at), .far_half(far_half), .far_upper(far_upper), .far_taken(far_taken), .far_answer(far_answer), .far_row(ram_in[32*TOGETHER-1:0])
    );

    wire [31:0] graphics_word, picture_pixel;
    wire [16*PAINTERS-1:0] shown;
    wire        shown_fresh;
    wire [15:0] shown_background, show_at;
    wire [9:0]  show_row;
    graphics #(.WIDTH(WIDTH), .HEIGHT(HEIGHT), .PAINTERS(PAINTERS), .WORDS(WORDS), .KEPT(KEPT),
               .LIGHT_X(LIGHT_X), .LIGHT_Y(LIGHT_Y), .LIGHT_Z(LIGHT_Z), .FILE(GRAPHICS_FILE),
               .PICTURES(PICTURES), .DOTS_FILE(DOTS_FILE), .COLOURS_FILE(COLOURS_FILE)) drawing (
        .clk(clk), .reset(reset), .start(start_drawing), .start_at(list_at), .done(drawing_done),
        .load(write && place == 5), .load_address(outside_address[17:2]), .load_data(data_in),
        .read(first && place == 5 && reading), .loaded(graphics_word),
        .look(first && place == 7 && reading), .look_address(outside_address[21:2]), .look_pixel(picture_pixel),
        .show(show), .show_side(show_side), .side(side), .show_at(show_at), .show_row(show_row), .shown(shown), .shown_fresh(shown_fresh),
        .shown_background(shown_background),
        .load_dot(write && place == 13), .load_colour(write && place == 14)
    );

    reg [1:0] screen_safe;                 // two steps, to line up with our clock
    reg       has_picture, started, swapped;
    wire      late;
    always @(posedge clk) begin
        screen_safe <= {screen_safe[0], screen_on};
        started <= !reset && (started || start_drawing);
        has_picture <= !reset && (has_picture || (KEPT == 1 ? start_drawing : started && drawing_done && show_side == side));
        // A finished picture is shown from the next break on. Until then no other may begin.
        // Only one per break, so that each picture is really shown.
        swapped <= !reset && screen_break && (swapped || show_side != side) && (swapped || drawing_done);
        if (reset) show_side <= 0;
        else if (drawing_done && ((screen_break && !swapped) || !screen_safe[1])) show_side <= side;
    end
    assign may_draw = KEPT == 1 ? screen_waits : !screen_safe[1] || show_side == side;
    screen #(.WIDTH(WIDTH), .HEIGHT(HEIGHT), .PAINTERS(PAINTERS), .ADDRESS(16),
             .SEEN_X(SEEN_X), .FRONT_X(FRONT_X), .SYNC_X(SYNC_X), .BACK_X(BACK_X),
             .SEEN_Y(SEEN_Y), .FRONT_Y(FRONT_Y), .SYNC_Y(SYNC_Y), .BACK_Y(BACK_Y)) monitor (
        .clk(clk), .reset(reset), .beat(beat), .first(first_tick), .reading(show_reads), .on(screen_safe[1]), .may_draw(screen_waits), .rests(screen_break), .drawing_starts(start_drawing),
        .ask(show), .ask_at(show_at), .ask_row(show_row), .can_read((KEPT == 2 && show_side != side) || (drawing_done && !start_drawing)),
        .pixels(shown), .fresh(shown_fresh), .background(shown_background),
        .has_picture(has_picture), .late(late), .colour(screen_colour),
        .next_line(screen_next_line), .next_picture(screen_next_picture), .seen(screen_seen)
    );

    reg        new_note;
    reg [1:0]  note_voice;
    reg [31:0] note;
    always @(posedge clk) begin
        new_note <= !reset && write && place == 8;
        if (write && place == 8) {note_voice, note} <= {outside_address[3:2], data_in};
    end
    sound music (.clk(clk), .reset(reset), .beat(beat), .write(new_note), .voice(note_voice), .note(note), .speaker(speaker));

    wire [31:0] flash_word;
    flash #(.SLOW(SLOW)) programs (
        .clk(clk), .reset(reset), .beat(beat), .go(write && place == 9), .address(data_in),
        .take(first && reading && place == 9), .word(flash_word), .ready(flash_ready),
        .select(flash_select), .bit_clock(flash_clock), .bit_out(flash_out), .talk(flash_talk), .bits_in(flash_in)
    );

    reg [31:0] time_now;
    always @(posedge clk) if (reset || beat) time_now <= reset ? 32'd0 : time_now + 32'd1;     // counts beats

    reg [7:0] say_byte;
    always @(posedge clk) begin
        say <= !reset && write && serial_data;
        if (write && serial_data) say_byte <= data_in[7:0];
    end

    wire [7:0] received;
    serial #(.TICKS_PER_BIT(TICKS_PER_BIT)) port (
        .clk(clk), .reset(reset), .wire_in(serial_in), .wire_out(serial_out),
        .send(say), .send_byte(say_byte), .busy(busy),
        .take(first && reading && serial_data), .received(received),
        .ready(byte_ready), .lost(lost)
    );

    reg [31:0] seen_pixel;
    always @(posedge clk) if (outside && reading && (first || waited != 0)) begin
        if (waited == 1) seen_pixel <= picture_pixel;
        case (place)                       // it may look too often, but the last look is the right one
            4'd1: other_data <= ram_word;
            4'd2: other_data <= engine_data;
            4'd3: other_data <= {30'd0, error, ai_done};
            4'd4: other_data <= outside_address[2] ? {31'd0, lost} : {24'd0, received};
            4'd5: other_data <= graphics_word;
            4'd6: other_data <= outside_address[2] ? {30'd0, late, screen_safe[1]} : 32'd1;
            4'd7: other_data <= seen_pixel;
            4'd9: other_data <= flash_word;
            4'd10: other_data <= time_now;
            default: other_data <= 32'd1;
        endcase
    end
endmodule
