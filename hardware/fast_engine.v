// The fast AI engine of Sillu Neo: 16 multipliers that are busy most of the time. At its full
// size it has 64: it works on 16 answers at the same time (TOGETHER) instead of 4.
//
// chip/engine.py explains the commands and does the same on every tick. In short:
//   - Inputs and answers are in one memory, weights in another. So the next 16 inputs can
//     arrive while the multipliers work. They wait in "slots" close to the multipliers.
//   - The weights memory has four banks, and each bank has its own lane. A lane takes its
//     next input that is not 0, and its bank gives the 4 (or 16) weights that belong to it.
//   - The commands after a LOOK are read while the LOOK is still working.
//   - A weight can be 4 bits: it says which of the 16 weights in a table is meant. So a model
//     needs half the memory. The table is changed by a command, before each layer.
//   - A command can fetch weights from the big RAM outside. While the lanes work with one half
//     of the weights memory, the next weights arrive in the other half.
//   - At full size another command only fetches the weights of inputs that are not 0. See flow.v.
//   - And there is a helper for language models, which does all that is not multiplying by weights.
//     See helper.v. It can also write keys and values into the weights memory.
//   - It can have four teams of 64 multipliers. All do the same on the same tick, each for its own
//     story or picture. So weights are brought once and used four times. A team has its own inputs
//     and answers, helper, and notebook for its story. An input is skipped if it is 0 for all teams.
module fast_engine #(
    parameter MEMORY_BYTES = 1024,         // for inputs and answers, a multiple of 16
    parameter TOGETHER = 4,                // answers at the same time: 4 or 16
    parameter WEIGHT_BYTES = 1024,         // a multiple of 4 x TOGETHER
    parameter PROGRAM_WORDS = 64,
    parameter HAS_RAM = 0,                 // 1: FETCH is a command
    parameter TEAMS = 1,                   // 4: only with HAS_RAM and TOGETHER = 16
    parameter PROGRAM_FILE = "",
    parameter WEIGHTS = ""                 // files: this name, then 0, 1, 2... f and ".hex"
) (
    input  wire        clk,
    input  wire        reset,
    input  wire        start,
    input  wire [1:0]  more_teams,         // how many work besides the first
    output reg         running,
    output reg         done,
    output reg         error,              // it met a bad command
    output reg  [31:0] ticks,

    input  wire        host_use,           // the processor looks at the inputs and answers
    input  wire        host_write,
    input  wire [31:0] host_address,       // counted in words of 32 bits. Team 1 follows team 0...
    input  wire [31:0] host_data_in,
    output wire [31:0] host_data_out,

    // The host can also change the commands and the weights, while it does not run.
    input  wire        change_command, change_weight,
    input  wire [31:0] change_address,     // which word
    input  wire [31:0] change_data,

    // The big RAM: ask for rows, and later they come in the same order.
    output wire        far_ask,
    output wire [26:0] far_at,             // which row of 4 x TOGETHER bytes
    output wire        far_half, far_upper,        // only half of it, and which
    input  wire        far_taken, far_answer,
    input  wire [32*TOGETHER-1:0] far_row
);
    localparam ROWS = MEMORY_BYTES / 16, WEIGHT_ROWS = WEIGHT_BYTES / (4 * TOGETHER);
    localparam PARTS = TOGETHER / 4;                        // words of 4 short answers
    localparam CW = $clog2(TOGETHER);
    function [7:0] digit(input integer n);
        digit = n < 10 ? 48 + n : 87 + n;
    endfunction
    localparam A = ROWS > 1 ? $clog2(ROWS) : 1;            // bits to count rows of 16 bytes
    localparam W = WEIGHT_ROWS > 1 ? $clog2(WEIGHT_ROWS) : 1;
    localparam P = $clog2(PROGRAM_WORDS);
    localparam STOP = 0, SET = 1, ADD = 2, LOOP = 7, SCALE = 8, SHIFT = 9, TABLE = 10, FETCH = 11, FLOW = 12, SCORE = 13, VEC = 14, LOOK = 15;
    localparam T = TEAMS > 1 ? $clog2(TEAMS) : 1;          // bits to choose a team
    genvar p, q, s, j, t;
    integer k;

    reg  [TEAMS-1:0] team_on;              // these work
    generate
        for (t = 0; t < TEAMS; t = t + 1) begin : who_works
            always @(posedge clk) if (reset) team_on[t] <= t == 0; else if (!running && start) team_on[t] <= t <= more_teams;
        end
    endgenerate

    // While no program runs, all storage here sleeps: it gets no clock. It stays awake a little
    // longer than the program, so that everything can come to rest.
    reg  [1:0]    tail;
    wire          awake = reset || running || start || tail != 0;
    always @(posedge clk) if (awake) tail <= reset ? 2'b11 : {tail[0], running};

    // 1. The command reader.
    reg  [P-1:0]  line;
    reg  signed [23:0] registers [0:7];
    reg           again [0:7];             // would a LOOP with this register jump?
    reg  [4:0]    shift;
    reg  [5:0]    scale_s;                 // for the helper
    reg  [16:0]   scale_m;
    wire [31:0]   command;
    wire [3:0]    name = command[31:28];
    wire [2:0]    r = command[26:24];
    wire signed [23:0] value = command[23:0];
    wire signed [23:0] chosen = registers[r];
    wire signed [23:0] new_value = name == SET ? value : chosen + (name == LOOP ? -24'sd1 : value);
    wire          is_look = name == LOOK || name == SCORE;
    wire          is_table = name == TABLE;
    wire          is_fetch = HAS_RAM && name == FETCH;
    wire          is_flow = HAS_RAM && PARTS > 1 && name == FLOW;
    wire          is_scale = HAS_RAM && PARTS > 1 && name == SCALE;
    wire          is_vec = HAS_RAM && PARTS > 1 && name == VEC;
    wire          bad = !(is_scale || is_vec || name == STOP || name == SET || name == ADD || name == LOOP || name == SHIFT || is_table || is_fetch || is_flow || is_look)
                        || (command[27] && !is_look && !is_vec);
    wire          idle, look_free, fetching, being_filled, still_used;
    wire          flow_on, helper_on;
    wire          go = running && !((name == SHIFT || is_table || is_flow || is_vec || name == STOP) && !idle) && !((is_look || is_fetch) && (flow_on || helper_on)) && !(is_look && !look_free)
                       && !(fetching && (name == STOP || bad || is_fetch || is_flow || is_vec || ((is_look || is_table) && being_filled)))
                       && !(is_fetch && still_used);
    wire          look = go && is_look;
    wire          read_table = go && is_table;
    wire [P-1:0]  next_line = !running ? {P{1'b0}} : name == LOOP && again[r] ? value[P-1:0] : line + 1'b1;

    table_of_words #(.WIDTH(32), .WORDS(PROGRAM_WORDS), .FILE(PROGRAM_FILE)) program_memory (
        .clk(clk), .enable(go || (!running && start)), .address(next_line), .data_out(command),
        .write(change_command), .write_at(change_address[P-1:0]), .data_in(change_data)
    );

    always @(posedge clk) begin
        if (reset) begin
            running <= 1'b0;
            done <= 1'b0;
            error <= 1'b0;
            ticks <= 32'd0;
        end else if (!running) begin
            if (start) begin
                running <= 1'b1;
                done <= 1'b0;
                error <= 1'b0;
                ticks <= 32'd0;
                line <= 0;
                shift <= 5'd0;
                for (k = 0; k < 8; k = k + 1) begin registers[k] <= 24'sd0; again[k] <= 1'b0; end
            end
        end else begin
            ticks <= ticks + 32'd1;
            if (go) begin
                line <= next_line;
                if (name == SET || name == ADD || name == LOOP) begin
                    registers[r] <= new_value;
                    again[r] <= !new_value[23] && new_value[22:1] != 0;    // more than 1
                end
                if (name == SHIFT) shift <= value[4:0];
                if (is_scale) {scale_s, scale_m} <= value[22:0];
                if (is_fetch) registers[0] <= registers[0] + value;
                if (is_table) registers[2] <= registers[2] + 4 * TOGETHER;
                if (is_look)                // the next answers go behind these
                    registers[3] <= registers[3] + (name == SCORE ? {16'd0, value[23:16]} << (CW + 2)
                                                                  : {16'd0, value[23:16]} << CW);
                if (name == STOP || bad) begin
                    running <= 1'b0;
                    done <= 1'b1;
                    error <= bad;
                end
            end
        end
    end

    // A story grows, so some LOOKs only need what is there so far: register 5 says which word it is.
    wire          some_answers = HAS_RAM && PARTS > 1 && value[14];
    wire          some_inputs = HAS_RAM && PARTS > 1 && value[15];
    wire [7:0]    groups_wanted = some_answers ? {4'd0, registers[5][7:4]} + 8'd1 : value[23:16];

    // 2. The loader: it fetches 16 inputs at a time, when a slot is free. "A window" is all
    // that a LOOK sees at once. The loader may be one window ahead of the lanes.
    reg           loading, load_keep, load_window;
    reg  [A+1:0]  load_at, load_row, load_first, load_step;        // counted in words
    reg  [11:0]   load_left, load_words, load_seen;
    reg  [3:0]    rows_left, load_rows;
    reg  [7:0]    windows_left;
    reg  [1:0]    ahead;                   // windows that are read, but not finished
    reg  [11:0]   window_words [0:1];      // how many words they have

    reg           arriving, in_window, in_keep;                    // memory answers on this tick
    reg  [1:0]    in_slot, in_turn;
    reg  [2:0]    in_count;
    reg  [11:0]   in_start;

    reg  [15:0]   left [0:3], all [0:3];   // which inputs of each slot are not 0
    reg  [3:0]    kept, slot_window;
    reg  [1:0]    turn [0:3];              // which bank has the first word
    reg  [11:0]   from [0:3];              // how many words of the window came before

    wire [3:0]    used;
    wire          free = used != 4'b1111;
    wire [1:0]    free_slot = !used[0] ? 2'd0 : !used[1] ? 2'd1 : !used[2] ? 2'd2 : 2'd3;
    wire          fetch = loading && free && !ahead[1];
    wire          row_end = load_left <= 4;
    wire          window_end = row_end && rows_left == 1;
    wire [2:0]    fetch_count = row_end ? load_left[2:0] : 3'd4;
    wire          next_window;             // the lanes go on with the next window

    always @(posedge clk) if (awake) begin
        arriving <= fetch && !reset;
        if (fetch) begin
            in_slot <= free_slot;
            in_window <= load_window;
            in_keep <= load_keep;
            in_turn <= load_at[1:0];
            in_count <= fetch_count;
            in_start <= load_seen;
            load_seen <= window_end ? 12'd0 : load_seen + fetch_count;
            load_left <= row_end ? load_words : load_left - 12'd4;
            load_at <= window_end ? load_first : row_end ? load_row + load_step : load_at + 4;
            if (row_end) begin
                load_row <= window_end ? load_first : load_row + load_step;
                rows_left <= window_end ? load_rows : rows_left - 4'd1;
            end
            if (window_end) begin
                window_words[load_window] <= load_seen + fetch_count;
                load_window <= !load_window;
                windows_left <= windows_left - 8'd1;
                if (windows_left == 1) loading <= 1'b0;
            end
        end
        if (look) begin
            loading <= 1'b1;
            load_keep <= value[12];        // it fits in the slots: read it once for all answers
            {load_at, load_row, load_first} <= {3{registers[1][A+3:2]}};
            load_step <= registers[4][A+3:2];
            {load_left, load_words} <= {2{some_inputs ? {6'd0, registers[5][7:2]} + 12'd1 : value[11:0]}};
            load_seen <= 12'd0;
            {rows_left, load_rows} <= {2{command[27:24]}};
            windows_left <= value[12] ? 8'd1 : groups_wanted;
        end
        ahead <= ahead + (fetch && window_end) - next_window;
        if (reset || !running) begin
            loading <= 1'b0;
            load_window <= 1'b0;
            ahead <= 2'd0;
        end
    end

    // 3. The groups of answers. When a group is finished, the biases of the next one are
    // read on the same tick, and the finished answers follow the pipeline to memory.
    reg           waiting, working, fresh, window;
    reg  [W-1:0]  new_weights, weights;    // rows of 16 bytes. "weights" is just after the biases
    reg  [A+1:0]  new_to, to;              // words
    reg  [7:0]    new_groups, groups;
    reg           new_whole, whole, new_keep, keep;    // whole: answers of 4 bytes
    reg           new_own, own;            // it looks back at a story, so each team uses its own notebook
    reg           new_some, some;          // it does not see all inputs, so "stride" says how many there are
    reg  [11:0]   new_stride, stride;
    reg           new_half, half;          // the weights have 4 bits, so each row is for two words
    wire          saves_whole;             // 16 answers of 4 bytes need the door for 4 ticks
    wire [3:0]    now;                     // slots with inputs for this group
    wire          some_left;
    wire          finished = working && !fresh && ahead != 0 && !(arriving && in_window == window) && !some_left && !saves_whole;
    wire          last_group = groups == 1;
    wire          more = finished && !last_group;
    wire          take = (finished ? last_group : !working) && waiting;
    wire          biases = more || take;
    wire [11:0]   words_now = some ? stride : window_words[window];
    wire [W-1:0]  next_weights = weights + (half ? {1'b0, words_now[11:1]} + words_now[0] : words_now);
    wire [W-1:0]  biases_at = more ? next_weights : new_weights;
    assign next_window = finished && (last_group || !keep);
    assign look_free = !loading && !waiting;

    always @(posedge clk) if (awake) begin
        fresh <= biases;
        if (biases) weights <= biases_at + 1'b1;
        if (finished) begin
            groups <= groups - 8'd1;
            to <= to + (whole ? TOGETHER : PARTS);
            if (last_group) working <= 1'b0;
        end
        if (next_window) window <= !window;
        if (take) begin
            {working, waiting} <= 2'b10;
            {to, groups, whole, keep, half, own, some, stride} <= {new_to, new_groups, new_whole, new_keep, new_half, new_own, new_some, new_stride};
        end
        if (go && is_flow) half <= value[13];
        if (look) begin
            waiting <= 1'b1;
            new_weights <= registers[2][CW + 2 +: W];
            new_to <= registers[3][A+3:2];
            new_groups <= groups_wanted;
            {new_whole, new_keep, new_half, new_own, new_some, new_stride} <= {name == SCORE, value[12], value[13], some_answers || some_inputs, some_inputs, value[11:0]};
        end
        if (reset || !running) {waiting, working, window} <= 3'b000;
    end

    // The RAM fills one half of the weights memory. A half is the highest bit of a row's number.
    localparam F = $clog2(32 / TOGETHER);  // FETCH counts pieces of 128 bytes: 8 rows, or 2
    reg  [W:0]    to_ask, to_come;         // rows
    reg  [W-1:0]  put_at;
    reg  [26:0]   next_row;
    reg           filled;                  // which half
    wire [W:0]    new_rows = value << F;
    // Smart fetching has its own way to ask, and nothing else works at the same time.
    localparam R = W < 8 ? W : 8;
    wire          flow_read, flow_ask, flow_half, flow_upper, flow_put_half, flow_put_upper;
    wire          flow_pop, flow_empty, flow_biases, flow_odd, flow_multiply, flow_move, flow_save, flow_whole;
    wire [A-1:0]  flow_read_at;
    wire [26:0]   flow_row;
    wire [R-1:0]  flow_put_at, flow_pop_at;
    wire [8*TEAMS-1:0] flow_number;
    wire [A+1:0]  flow_to;
    wire [128*TEAMS-1:0] numbers_out;      // from the memories with inputs and answers
    generate
        if (HAS_RAM && PARTS > 1) begin : smart
            flow #(.A(A), .R(R), .TEAMS(TEAMS)) flow (
                .clk(clk), .awake(awake), .reset(reset || !running), .start(go && is_flow),
                .words(value[11:0]), .blocks(value[23:16]), .half(value[13]), .whole(command[26]),
                .inputs_at(registers[1][A+3:4]), .answers_at(registers[3][A+3:2]), .first({3'd0, registers[0]} << F),
                .active(flow_on), .read(flow_read), .read_at(flow_read_at), .numbers(numbers_out), .team_on(team_on),
                .ask(flow_ask), .ask_at(flow_row), .ask_half(flow_half), .ask_upper(flow_upper),
                .taken(far_taken && flow_on), .answer(far_answer && flow_on),
                .put_at(flow_put_at), .put_half(flow_put_half), .put_upper(flow_put_upper),
                .pop(flow_pop), .pop_empty(flow_empty), .pop_biases(flow_biases), .pop_at(flow_pop_at),
                .pop_number(flow_number), .pop_odd(flow_odd),
                .multiply_2(flow_multiply), .move_2(flow_move), .save_2(flow_save), .to(flow_to), .to_whole(flow_whole)
            );
        end else begin : simple
            assign {flow_on, flow_read, flow_ask, flow_half, flow_upper, flow_put_half, flow_put_upper, flow_pop, flow_empty,
                    flow_biases, flow_odd, flow_multiply, flow_move, flow_save, flow_whole} = 15'd0;
            assign {flow_read_at, flow_row, flow_put_at, flow_pop_at, flow_number, flow_to} = 0;
        end
    endgenerate
    // The helper has the memories for itself too.
    wire [TEAMS-1:0] helpers_on, helper_read, helper_keep;
    wire [A*TEAMS-1:0] helper_read_at, helper_save_at;
    wire [4*TEAMS-1:0] helper_save;
    wire [128*TEAMS-1:0] helper_saved;
    wire [W*TEAMS-1:0] helper_keep_at;
    wire [512*TEAMS-1:0] helper_kept;
    wire [64*TEAMS-1:0] helper_bytes;
    assign helper_on = helpers_on != 0;    // the slowest one decides
    generate
        for (t = 0; t < TEAMS; t = t + 1) begin : helpers
        if (HAS_RAM && PARTS > 1) begin : language
            helper #(.A(A), .W(W)) helper (
                .clk(clk), .awake(awake), .reset(reset || !running), .start(go && is_vec && team_on[t]), .active(helpers_on[t]),
                .new_job(command[27:24]), .rows(value[11:0]), .anew(value[14]), .by_ratio(value[15]), .by_fitting(value[16]),
                .from_1(registers[1][A+3:4]), .from_2(registers[2][A+3:4]), .to_3(registers[3][A+3:4]),
                .story_at(registers[2][CW + 2 +: W]), .word_now(registers[5][7:0]), .scale_m(scale_m), .scale_s(scale_s),
                .read(helper_read[t]), .read_at(helper_read_at[A*t +: A]), .numbers(numbers_out[128*t +: 128]),
                .save(helper_save[4*t +: 4]), .save_at(helper_save_at[A*t +: A]), .saved(helper_saved[128*t +: 128]),
                .keep(helper_keep[t]), .keep_at(helper_keep_at[W*t +: W]), .kept(helper_kept[512*t +: 512]), .kept_bytes(helper_bytes[64*t +: 64])
            );
        end else begin : no_language
            assign {helpers_on[t], helper_read[t], helper_keep[t], helper_save[4*t +: 4]} = 0;
            assign {helper_read_at[A*t +: A], helper_save_at[A*t +: A], helper_saved[128*t +: 128]} = 0;
            assign {helper_keep_at[W*t +: W], helper_kept[512*t +: 512], helper_bytes[64*t +: 64]} = 0;
        end
        end
    endgenerate
    assign far_ask = to_ask != 0 || flow_ask;
    assign far_at = flow_on ? flow_row : next_row;
    assign far_half = flow_half;
    assign far_upper = flow_upper;
    assign fetching = to_come != 0;
    assign being_filled = registers[2][CW + 1 + W] == filled;
    assign still_used = (waiting && new_weights[W-1] == registers[7][CW + 1 + W])
                        || (working && weights[W-1] == registers[7][CW + 1 + W]);
    always @(posedge clk) if (awake) begin
        if (far_taken && !flow_on) begin
            to_ask <= to_ask - 1'b1;
            next_row <= next_row + 27'd1;
        end
        if (far_answer && !flow_on) begin
            to_come <= to_come - 1'b1;
            put_at <= put_at + 1'b1;
        end
        if (go && is_fetch) begin
            {to_ask, to_come} <= {2{new_rows}};
            next_row <= {3'd0, registers[0]} << F;
            put_at <= registers[7][CW + 2 +: W];
            filled <= registers[7][CW + 1 + W];
        end
        if (reset || !running) {to_ask, to_come} <= 0;
    end

    // 4. The slots and the lanes. Each lane looks for its first input that is not 0.
    wire [15:0]   arrived;                 // which of them are real and not 0
    wire [15:0]   picked [0:3];
    wire [15:0]   mine [0:3];              // for each lane: 4 slots with 4 words each
    wire [3:0]    lane_on;
    wire [W-1:0]  lane_at [0:3];
    wire [32*TEAMS-1:0] lane_numbers;      // for each team, and each lane
    wire [3:0]    lane_odd;                // it needs the second half of a row with small weights
    generate
        for (p = 0; p < 4; p = p + 1) begin : word
            wire [1:0] order = p - in_turn;
            for (q = 0; q < 4; q = q + 1) begin : byte_of
                wire [TEAMS-1:0] by;       // who needs it
                for (t = 0; t < TEAMS; t = t + 1) begin : who
                    assign by[t] = team_on[t] && numbers_out[128*t + 32*p + 8*q +: 8] != 0;
                end
                assign arrived[4*p + q] = order < in_count && by != 0;
            end
        end
        for (s = 0; s < 4; s = s + 1) begin : slot
            assign used[s] = kept[s] || left[s] != 0 || (arriving && in_slot == s);
            assign now[s] = slot_window[s] == window;
            always @(posedge clk) if (awake) begin
                left[s] <= left[s] & ~picked[s];
                if (more && keep && now[s] && kept[s]) left[s] <= all[s];  // again, for the next answers
                if (next_window && now[s]) kept[s] <= 1'b0;
                if (arriving && in_slot == s) begin
                    left[s] <= arrived;
                    all[s] <= arrived;
                    kept[s] <= in_keep;
                    slot_window[s] <= in_window;
                    turn[s] <= in_turn;
                    from[s] <= in_start;
                end
                if (reset || !running) {left[s], kept[s]} <= 17'd0;
            end
        end
        for (q = 0; q < 4; q = q + 1) begin : lane
            reg [3:0] place;               // the slot (2 bits) and the word in it
            for (s = 0; s < 4; s = s + 1) begin : of
                for (p = 0; p < 4; p = p + 1) begin : bit_of
                    assign mine[q][4*s + p] = now[s] && left[s][4*p + q];
                    assign picked[s][4*p + q] = lane_on[q] && place == 4*s + p;
                end
            end
            always @* begin : look_for_it
                integer i;
                place = 4'd0;
                for (i = 15; i >= 0; i = i - 1) if (mine[q][i]) place = i;
            end
            // There is nothing left to do when biases are read, so both can use the same door.
            assign lane_on[q] = mine[q] != 0 && working;
            wire [1:0] order = place[1:0] - turn[place[3:2]];
            wire [11:0] word_at = from[place[3:2]] + order;
            assign lane_at[q] = weights + (half ? {1'b0, word_at[11:1]} : word_at);
            assign lane_odd[q] = word_at[0];
            // The inputs themselves wait here.
            for (t = 0; t < TEAMS; t = t + 1) begin : of_team
                wire [31:0] seen;
                for (p = 0; p < 4; p = p + 1) begin : store
                    reg [7:0] inputs [0:3];
                    always @(posedge clk) if (arriving) inputs[in_slot] <= numbers_out[128*t + 32*p + 8*q +: 8];
                    assign seen[8*p +: 8] = inputs[place[3:2]];
                end
                assign lane_numbers[32*t + 8*q +: 8] = seen[8*place[1:0] +: 8];
            end
        end
    endgenerate
    assign some_left = |{mine[0], mine[1], mine[2], mine[3]};

    // 5. The pipeline. Tick 1: memory gives the weights, and they are multiplied. Tick 2: the
    // four lanes are added. Tick 3: that goes to the totals. Tick 4: finished answers are saved.
    wire [32*TOGETHER-1:0] weights_out;
    reg  [3:0]    on_1;
    reg           on_2, on_3, biases_1, biases_2, biases_3;
    reg           save_1, save_2, save_3, save_4, whole_1, whole_2, whole_3, whole_4;
    reg  [A+1:0]  to_1, to_2, to_3, to_4;
    reg  [32*TOGETHER-1:0] held;           // biases that wait
    reg           flow_moves_1;
    reg  [1:0]    row;                     // which part of 16 whole answers is saved now
    wire          more_rows = PARTS > 1 && save_4 && whole_4 && row != 3;
    assign saves_whole = PARTS > 1 && ((save_1 && whole_1) || (save_2 && whole_2) || (save_3 && whole_3));
    assign idle = !flow_on && !helper_on && !loading && !waiting && !working && !(save_1 || save_2 || save_3 || save_4);
    always @(posedge clk) if (awake) begin
        on_1 <= lane_on | {4{flow_pop && !flow_biases}};
        on_2 <= on_1 != 0 && !flow_on;     // a FLOW does not need these sums
        on_3 <= on_2;
        {biases_3, biases_2, biases_1} <= {biases_2, biases_1, biases};
        {save_4, save_3, save_2, save_1} <= {save_3 || flow_save, save_2, save_1, finished};
        {whole_4, whole_3, whole_2, whole_1} <= {whole_3, whole_2, whole_1, whole};
        {to_4, to_3, to_2, to_1} <= {to_3, to_2, to_1, to};
        if (flow_save) {to_4, whole_4} <= {flow_to, flow_whole};
        row <= more_rows ? row + 2'd1 : 2'd0;
        if (more_rows) begin
            {save_4, whole_4} <= 2'b11;
            to_4 <= to_4 + 4;
        end
        flow_moves_1 <= flow_pop && flow_biases;
        if (biases_1 || flow_moves_1) held <= weights_out;
        if (reset || !running) {on_1, on_2, on_3, biases_1, biases_2, biases_3, save_1, save_2, save_3, save_4} <= 0;
    end
    // The 16 weights that small ones stand for. They arrive one tick after the command. ("half" is
    // still right one tick after the lanes: a group is never finished before that.)
    reg  [127:0]  table_now;
    reg           table_1;
    always @(posedge clk) if (awake) begin
        table_1 <= read_table;
        if (table_1) table_now <= weights_out[127:0];
    end
    wire [32*TOGETHER*TEAMS-1:0] notebooks_out;            // (those of team 0 are the same as weights_out)
    wire [128*TEAMS-1:0] saved_now;
    generate
        for (t = 0; t < TEAMS; t = t + 1) begin : team
        reg  [32*TOGETHER-1:0] answers;    // to save
        reg  signed [31:0] totals [0:TOGETHER-1];
        wire [18*TOGETHER-1:0] products [0:3];
        wire [32*TOGETHER-1:0] whole_answers;
        wire [8*TOGETHER-1:0]  short_answers;
        // "own" is still right one tick after the lanes, like "half".
        wire [32*TOGETHER-1:0] seen_weights = t > 0 && own && !flow_on ? notebooks_out[32*TOGETHER*t +: 32*TOGETHER] : weights_out;
        for (q = 0; q < 4; q = q + 1) begin : multiply
            reg signed [7:0] number;
            reg odd;
            always @(posedge clk) if (team_on[t])
                if (flow_on) {odd, number} <= {flow_odd, flow_number[8*t +: 8]};
                else if (lane_on[q]) {odd, number} <= {lane_odd[q], lane_numbers[32*t + 8*q +: 8]};
            // Without work the products become 0 once, and then they sleep.
            wire works = on_1[q] && team_on[t];
            reg  worked;
            always @(posedge clk) if (awake) worked <= reset || works;
            wire [8*TOGETHER-1:0] bytes = seen_weights[8*TOGETHER*q +: 8*TOGETHER];
            wire [4*TOGETHER-1:0] little = flow_on ? weights_out[4*TOGETHER*(q + 4*odd) +: 4*TOGETHER]
                                                   : bytes[4*TOGETHER*odd +: 4*TOGETHER];
            for (j = 0; j < TOGETHER; j = j + 1) begin : one
                wire signed [7:0] weight = half ? table_now[8*little[4*j +: 4] +: 8] : bytes[8*j +: 8];
                reg signed [15:0] product;
                always @(posedge clk) if (reset || works || worked) product <= works ? number * weight : 16'sd0;
                assign products[q][18*j +: 18] = {{2{product[15]}}, product};
            end
        end
        for (j = 0; j < TOGETHER; j = j + 1) begin : answer
            wire signed [31:0] total = totals[j];
            // For a FLOW there are three more groups of totals. Finished ones move towards this one.
            wire signed [31:0] next [1:4];
            assign next[4] = held[32*j +: 32];
            for (q = 1; q < 4; q = q + 1) begin : more_totals
                if (HAS_RAM && PARTS > 1) begin : real_one
                    reg signed [31:0] other;
                    wire signed [17:0] one = products[q][18*j +: 18];
                    always @(posedge clk) if (team_on[t])
                        if (flow_move) other <= next[q + 1];
                        else if (flow_multiply) other <= other + one;
                    assign next[q] = other;
                end else begin : none
                    assign next[q] = 32'sd0;
                end
            end
            reg signed [17:0] sum;
            always @(posedge clk) if (team_on[t]) begin
                if (on_2) sum <= products[0][18*j +: 18] + products[1][18*j +: 18]
                                 + products[2][18*j +: 18] + products[3][18*j +: 18];
                if (biases_3) totals[j] <= held[32*j +: 32];
                else if (flow_move) totals[j] <= next[1];
                else if (on_3 || flow_multiply) totals[j] <= total + (flow_on ? $signed(products[0][18*j +: 18]) : sum);
            end
            // Round, divide by 2 "shift" times, then keep it between 0 and 127. To round, the
            // last bit that falls off is added again.
            wire [32:0] shrunk = {total, 1'b0} >> shift;       // only used if it is not negative
            wire [7:0]  rounded = {1'b0, shrunk[7:1]} + {7'd0, shrunk[0]};
            wire [7:0]  shorter = total[31] ? 8'd0 : shrunk[32:8] != 0 || rounded[7] ? 8'd127 : rounded;
            assign whole_answers[32*j +: 32] = total;
            assign short_answers[8*j +: 8] = shorter;
        end
        always @(posedge clk) if (team_on[t])
            if (save_3 || flow_save) answers <= (flow_save ? flow_whole : whole_3) ? whole_answers : {4{short_answers}};
            else if (more_rows) answers <= answers >> 128;
        assign saved_now[128*t +: 128] = answers[127:0];
        end
    endgenerate

    // 6. The two memories, with four banks of 32 bits each. Each bank has one door for
    // reading and, for inputs and answers, another one for writing.
    reg [1:0] host_bank;
    reg [T-1:0] host_team;
    wire [T-1:0] host_team_now = TEAMS > 1 ? host_address[A+2 +: T] : 1'b0;
    always @(posedge clk) if (host_use) {host_team, host_bank} <= {host_team_now, host_address[1:0]};
    wire [127:0] host_row = numbers_out[128*host_team +: 128];
    assign host_data_out = host_row[32*host_bank +: 32];
    generate
        for (t = 0; t < TEAMS; t = t + 1) begin : numbers_of
        for (p = 0; p < 4; p = p + 1) begin : bank
            wire [A-1:0] load_place = load_at[A+1:2] + (load_at[1:0] > p);
            wire         save = save_4 && (whole_4 || PARTS > 1 || to_4[1:0] == p);
            wire         by_host = !running && host_use && host_address[1:0] == p && host_team_now == t;
            two_door_memory #(.WORDS(ROWS)) numbers (
                .clk(clk),
                .read(running ? team_on[t] && (fetch || flow_read || helper_read[t]) : by_host && !host_write),
                .read_at(running ? (helper_on ? helper_read_at[A*t +: A] : flow_on ? flow_read_at : load_place) : host_address[A+1:2]), .data_out(numbers_out[128*t + 32*p +: 32]),
                .write(running ? team_on[t] && (save || helper_save[4*t + p]) : by_host && host_write),
                .write_at(running ? (helper_on ? helper_save_at[A*t +: A] : to_4[A+1:2]) : host_address[A+1:2]),
                .data_in(running ? (helper_on ? helper_saved[128*t + 32*p +: 32] : saved_now[128*t + 32*p +: 32]) : host_data_in)
            );
        end
        end
    endgenerate
    // The weights: each lane has its own memory, or four next to each other for 16 answers. Then
    // only two of them work if the weights are small.
    wire [CW-1:0] change_column = change_address[CW-1:0];
    wire [T-1:0]  change_team = TEAMS > 1 ? change_address[CW + W +: T] : 1'b0;
    wire          all_read = biases || read_table || (flow_pop && !flow_empty && flow_biases);
    wire [W-1:0]  all_at = flow_on ? flow_pop_at : read_table ? registers[2][CW + 2 +: W] : biases_at;
    generate
        for (p = 0; p < TOGETHER; p = p + 1) begin : column
            wire upper = p % 16 >= 8;       // of the row, for smart fetching
            wire flow_needed = flow_pop && !flow_biases && (!half || flow_odd == upper);
            wire flow_put = !flow_on || !flow_put_half || flow_put_upper == upper;
            wire needed = lane_on[4*p/TOGETHER] && !(PARTS > 1 && half && lane_odd[4*p/TOGETHER] != (p % PARTS >= PARTS / 2));
            fixed_memory #(.WORDS(WEIGHT_ROWS),
                           .FILE(WEIGHTS != "" ? {WEIGHTS, digit(p), ".hex"} : "")) weights (
                .clk(clk), .read(all_read || needed || flow_needed),
                .address(all_read || flow_on ? all_at : lane_at[4*p/TOGETHER]), .data_out(weights_out[32*p +: 32]),
                .write((far_answer && flow_put) || (change_weight && change_column == p && change_team == 0) || (helper_keep[0] && helper_bytes[4*p +: 4] != 0)),
                .bytes(helper_on ? helper_bytes[4*p +: 4] : 4'b1111),
                .write_at(helper_on ? helper_keep_at[W-1:0] : far_answer ? (flow_on ? flow_put_at : put_at) : change_address[CW +: W]),
                .data_in(helper_on ? helper_kept[32*p +: 32] : far_answer ? far_row[32*p +: 32] : change_data));
            assign notebooks_out[32*p +: 32] = weights_out[32*p +: 32];
            // The notebooks of the other teams.
            for (t = 1; t < TEAMS; t = t + 1) begin : notebook
                fixed_memory #(.WORDS(WEIGHT_ROWS),
                               .FILE(WEIGHTS != "" ? {WEIGHTS, digit(p), "_", digit(t), ".hex"} : "")) words (
                    .clk(clk), .read(needed && own && team_on[t]),
                    .address(lane_at[4*p/TOGETHER]), .data_out(notebooks_out[32*(TOGETHER*t + p) +: 32]),
                    .write((change_weight && change_column == p && change_team == t) || (helper_keep[t] && helper_bytes[64*t + 4*p +: 4] != 0)),
                    .bytes(helper_on ? helper_bytes[64*t + 4*p +: 4] : 4'b1111),
                    .write_at(helper_on ? helper_keep_at[W*t +: W] : change_address[CW +: W]),
                    .data_in(helper_on ? helper_kept[512*t + 32*p +: 32] : change_data));
            end
        end
    endgenerate
endmodule

// One place can be read while another is written. It answers one tick after it is asked.
module two_door_memory #(
    parameter WORDS = 64
) (
    input  wire        clk,
    input  wire        read,
    input  wire [(WORDS > 1 ? $clog2(WORDS) : 1)-1:0] read_at,
    output reg  [31:0] data_out,
    input  wire        write,
    input  wire [(WORDS > 1 ? $clog2(WORDS) : 1)-1:0] write_at,
    input  wire [31:0] data_in
);
    reg [31:0] words [0:WORDS-1];
    genvar part;                           // in parts, because Yosys only counts to 4000
    generate
        for (part = 0; part < WORDS; part = part + 1024) begin : empty
            integer k;
            initial for (k = 0; k < 1024 && part + k < WORDS; k = k + 1) words[part + k] = 32'd0;
        end
    endgenerate
    always @(posedge clk) begin
        if (write) words[write_at] <= data_in;
        if (read) data_out <= write && write_at == read_at ? 32'bx : words[read_at];
    end
endmodule

// Numbers that change when a program is loaded, or when a story grows.
module fixed_memory #(
    parameter WORDS = 64,
    parameter FILE = ""
) (
    input  wire        clk,
    input  wire        read,
    input  wire [(WORDS > 1 ? $clog2(WORDS) : 1)-1:0] address,
    output reg  [31:0] data_out,
    input  wire        write,
    input  wire [3:0]  bytes,              // which of the 4 bytes change
    input  wire [(WORDS > 1 ? $clog2(WORDS) : 1)-1:0] write_at,
    input  wire [31:0] data_in
);
    reg [31:0] words [0:WORDS-1];
    generate
        if (FILE != "") begin : fill
            initial $readmemh(FILE, words);
        end
    endgenerate
    always @(posedge clk) begin
        if (write && bytes[0]) words[write_at][7:0] <= data_in[7:0];
        if (write && bytes[1]) words[write_at][15:8] <= data_in[15:8];
        if (write && bytes[2]) words[write_at][23:16] <= data_in[23:16];
        if (write && bytes[3]) words[write_at][31:24] <= data_in[31:24];
        if (read) data_out <= write && write_at == address ? 32'bx : words[address];
    end
endmodule

// The same for a few words, made of logic cells instead of a memory block. The answer
// also comes one tick after the question, but much earlier in that tick.
module table_of_words #(
    parameter WIDTH = 32,
    parameter WORDS = 128,
    parameter FILE = ""
) (
    input  wire                     clk,
    input  wire                     enable,
    input  wire [$clog2(WORDS)-1:0] address,
    output reg  [WIDTH-1:0]         data_out,
    input  wire                     write,
    input  wire [$clog2(WORDS)-1:0] write_at,
    input  wire [WIDTH-1:0]         data_in
);
    (* ram_style = "distributed" *) reg [WIDTH-1:0] words [0:WORDS-1];
    generate
        if (FILE != "") begin : fill
            initial $readmemh(FILE, words);
        end
    endgenerate
    always @(posedge clk) begin
        if (write) words[write_at] <= data_in;
        if (enable) data_out <= words[address];
    end
endmodule
