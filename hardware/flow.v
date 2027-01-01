// Smart fetching: only the weights that count come from the big RAM.
//
// Most inputs of a layer are often 0, and then their weights do not matter. So in the RAM all
// weights of one input lie together (for 64 answers), and we look at the inputs first. Only
// for those that are not 0 we ask the RAM. When the weights arrive, all 64 multipliers
// multiply them by that one input, and 64 totals grow at the same time. Then they are not
// needed any more. chip/engine.py (FLOW) does the same on every tick.
//
//   the asker     reads the inputs, 16 at a time, and asks for 4 rows of biases and then for
//                 the weights. It goes on with the next 64 answers without waiting
//   the ring      the first rows of the weights memory. What arrives waits there for its turn.
//                 For each row a small note says which input belongs to it
//   the worker    takes one row per tick out of the ring. A row of biases moves all totals on
//                 by 16 places. So the finished ones come out to be saved at the same time
module flow #(
    parameter A = 6,                       // bits to count rows of 16 inputs
    parameter R = 8,                       // the ring has 2^R rows
    parameter TEAMS = 1                    // each has its own inputs, for the same weights
) (
    input  wire         clk, reset,
    input  wire         awake,             // the AI engine is awake
    input  wire         start,
    input  wire [11:0]  words,             // inputs / 4
    input  wire [7:0]   blocks,            // answers / 64
    input  wire         half, whole,       // weights of 4 bits; answers of 4 bytes
    input  wire [A-1:0] inputs_at,
    input  wire [A+1:0] answers_at,        // counted in words
    input  wire [26:0]  first,             // row of the RAM
    output reg          active,

    output wire         read,              // the memory with the inputs
    output wire [A-1:0] read_at,
    input  wire [128*TEAMS-1:0] numbers,
    input  wire [TEAMS-1:0] team_on,

    output wire         ask,               // the RAM
    output wire [26:0]  ask_at,
    output wire         ask_half, ask_upper,       // only 32 bytes of the row, and which
    input  wire         taken, answer,
    output wire [R-1:0] put_at,
    output wire         put_half, put_upper,       // only this half of the row arrives

    output wire         pop,               // the worker takes this row
    output wire         pop_empty,         // or none: only the last answers must come out
    output wire         pop_biases,
    output wire [R-1:0] pop_at,
    output wire [8*TEAMS-1:0] pop_number,
    output wire         pop_odd,
    output reg          multiply_2, move_2, save_2,        // two ticks later
    output reg  [A+1:0] to,
    output wire         to_whole
);
    // Without a job everything here sleeps.
    reg  [1:0]    tail;
    wire          up = awake && (reset || start || active || tail != 0);
    always @(posedge clk) if (up) tail <= reset ? 2'b11 : {tail[0], active};

    // What to do, for all blocks.
    reg  [11:0]   all_words;
    reg           is_half, is_whole;
    reg  [A-1:0]  from;
    wire [9:0]    all_rows = (all_words + 12'd3) >> 2;

    // 1. The asker.
    reg  [7:0]    blocks_left;
    // Rows of the RAM. The long sums are ready before they are needed, to keep the clock fast.
    reg  [26:0]   base, bias_at;           // this block, and its next biases
    reg  [26:0]   next_base, now_base;     // the weights that belong to a row of inputs
    reg  [22:0]   now_carry;               // now_base / 16 + 1
    reg  [14:0]   block_rows;
    reg  [2:0]    biases_left;
    reg  [9:0]    rows_left;               // of inputs, to read
    reg  [A-1:0]  row;
    reg           read_1, kept;            // "numbers" are new, or were not used yet
    reg  [128*TEAMS-1:0] now;              // 16 inputs (of each team), and which of them still need weights
    reg  [15:0]   left;
    reg  [9:0]    next_row;
    reg  [R:0]    asked, came, popped;     // rows of the ring so far
    reg  [8*TEAMS+1:0] notes [0:(1<<R)-1]; // {biases, odd, input of each team}
    wire [8*TEAMS-1:0] picked;
    reg  [3:0]    pick;
    always @* begin : look_for_it
        integer i;
        pick = 4'd0;
        for (i = 15; i >= 0; i = i - 1) if (left[i]) pick = i;
    end
    wire          biases = biases_left != 0;
    wire [R:0]    in_ring = asked - popped;
    assign ask = active && !in_ring[R] && (biases || left != 0);
    assign ask_half = active && !biases && is_half;
    assign ask_upper = pick[0];
    wire [4:0]    low = now_base[3:0] + (is_half ? pick >> 1 : pick);
    assign ask_at = biases ? bias_at : {low[4] ? now_carry : now_base[26:4], low[3:0]};
    wire [26:0]   new_base = base + block_rows;
    wire          valid = read_1 || kept;
    wire          empty = left == 0 || (!biases && taken && (left & (left - 16'd1)) == 0);
    wire          use_next = valid && empty;
    assign read = active && rows_left != 0 && (!valid || use_next);
    assign read_at = row;
    wire          block_ends = active && blocks_left != 0 && !biases && rows_left == 0 && !valid && empty;
    // The last row of inputs may have fewer than 16.
    wire [11:0]   words_before = {next_row, 2'b00};
    wire [11:0]   words_here = all_words - words_before;
    wire [15:0]   used;
    genvar g, t;
    generate
        for (g = 0; g < 16; g = g + 1) begin : is_used
            wire [TEAMS-1:0] by;           // who needs it
            for (t = 0; t < TEAMS; t = t + 1) begin : who
                assign by[t] = team_on[t] && numbers[128*t + 8*g +: 8] != 0;
            end
            assign used[g] = by != 0 && words_here > g / 4;
        end
        for (t = 0; t < TEAMS; t = t + 1) begin : pick_it
            wire [127:0] mine = now[128*t +: 128];
            assign picked[8*t +: 8] = mine[8*pick +: 8];
        end
    endgenerate
    always @(posedge clk) if (up) begin
        read_1 <= read;
        kept <= valid && !use_next;
        if (read) begin
            row <= row + 1'b1;
            rows_left <= rows_left - 10'd1;
        end
        if (taken) begin
            asked <= asked + 1'b1;
            notes[asked[R-1:0]] <= {biases, !biases && is_half && pick[0], picked};
            if (biases) {biases_left, bias_at} <= {biases_left - 3'd1, bias_at + 27'd1};
            else left <= left & (left - 16'd1);
        end
        if (use_next) begin
            now <= numbers;
            left <= used;
            {now_base, now_carry} <= {next_base, next_base[26:4] + 23'd1};
            next_base <= next_base + (is_half ? 27'd8 : 27'd16);
            next_row <= next_row + 10'd1;
        end
        if (block_ends) begin
            blocks_left <= blocks_left - 8'd1;
            {base, bias_at, next_base} <= {new_base, new_base, new_base + 27'd4};
            if (blocks_left != 1) biases_left <= 3'd4;
            rows_left <= blocks_left != 1 ? all_rows : 10'd0;
            row <= from;
            next_row <= 10'd0;
        end
        if (start) begin
            {is_half, is_whole, all_words, from} <= {half, whole, words, inputs_at};
            {blocks_left, biases_left} <= {blocks, 3'd4};
            {base, bias_at, next_base} <= {first, first, first + 27'd4};
            block_rows <= 15'd4 + (half ? {words, 1'b0} : {words, 2'b00});
            rows_left <= (words + 12'd3) >> 2;
            row <= inputs_at;
            {next_row, left, asked} <= 0;
        end
        if (reset) {read_1, kept} <= 2'b00;
    end

    // 2. The ring.
    wire [8*TEAMS+1:0] note_of_new = notes[came[R-1:0]];
    assign put_at = came[R-1:0];
    assign put_half = is_half && !note_of_new[8*TEAMS + 1];
    assign put_upper = note_of_new[8*TEAMS];
    always @(posedge clk)
        if (start) came <= 0;
        else if (answer) came <= came + 1'b1;

    // 3. The worker. At the end nothing is left in the ring, and the last totals move out.
    reg  [2:0]    moves_left, first_moves; // until everything is out; until totals are real
    reg  [1:0]    gap;                     // 16 whole answers need 4 ticks to be saved
    reg           move_1, save_1, multiply_1;
    wire [8*TEAMS+1:0] note = notes[popped[R-1:0]];
    assign to_whole = is_whole;
    assign pop_empty = blocks_left == 0 && asked == popped;
    assign pop_biases = pop_empty || note[8*TEAMS + 1];
    assign pop = active && (pop_empty ? moves_left != 0 : came != popped) && !(pop_biases && gap != 0);
    assign pop_at = popped[R-1:0];
    assign pop_number = note[8*TEAMS-1:0];
    assign pop_odd = note[8*TEAMS];
    always @(posedge clk) if (up) begin
        if (gap != 0) gap <= gap - 2'd1;
        if (pop) begin
            if (!pop_empty) popped <= popped + 1'b1;
            else moves_left <= moves_left - 3'd1;
            if (pop_biases && first_moves != 0) first_moves <= first_moves - 3'd1;
            if (pop_biases && first_moves == 0 && is_whole) gap <= 2'd3;
        end
        multiply_1 <= pop && !pop_biases;
        move_1 <= pop && pop_biases;
        save_1 <= pop && pop_biases && first_moves == 0;
        {multiply_2, move_2, save_2} <= {multiply_1, move_1, save_1};
        if (save_2) to <= to + (is_whole ? 16 : 4);
        if (moves_left == 0 && !move_1 && !move_2) active <= 1'b0;
        if (start) begin
            active <= 1'b1;
            {moves_left, first_moves, gap, popped} <= {3'd4, 3'd4, 2'd0, {(R+1){1'b0}}};
            to <= answers_at;
        end
        if (reset) {active, multiply_1, move_1, save_1, multiply_2, move_2, save_2} <= 7'd0;
    end
endmodule
