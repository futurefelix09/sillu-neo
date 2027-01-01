// The helper: all that a language model needs besides multiplying by weights. chip/helper.py
// explains the jobs and does the same. It works on 4 numbers of 32 bits per tick:
//
//   1  a row of 4 numbers comes from the memory (some jobs need two rows, so they take two ticks)
//   2  four multipliers (two ticks)       5  the shift is rounded
//   3  pairs are added (only for TURN)    6  the job's own step: a table or an addition
//   4  shift                              7  it is made smaller, and then saved
//
// Three more parts work on their own: one finds 1 / a sum or 1 / a root bit by bit, one keeps the best
// 8 scores, and one writes keys and values into the weights memory.
module helper #(
    parameter A = 6,                       // bits to count rows of the memory with numbers
    parameter W = 8                        // and of the weights memory
) (
    input  wire         clk, reset,
    input  wire         awake,             // the AI engine is awake
    input  wire         start,
    input  wire [3:0]   new_job,
    input  wire [11:0]  rows,              // numbers / 4
    input  wire         anew, by_ratio, by_fitting,
    input  wire [A-1:0] from_1, from_2, to_3,      // the places r1, r2, r3
    input  wire [W-1:0] story_at,          // r2 in the weights memory
    input  wire [7:0]   word_now,          // which word of the story
    input  wire [16:0]  scale_m,
    input  wire [5:0]   scale_s,
    output reg          active,

    output wire         read,
    output wire [A-1:0] read_at,
    input  wire [127:0] numbers,
    output reg  [3:0]   save,              // one bit for each of the 4 words
    output reg  [A-1:0] save_at,
    output wire [127:0] saved,

    output reg          keep,              // write into the weights memory
    output reg  [W-1:0] keep_at,
    output reg  [511:0] kept,
    output reg  [63:0]  kept_bytes
);
    localparam ADD = 0, LENGTH = 1, FIT = 2, WIDE = 3, TURN = 4, SHARES = 5, GLOW = 6, GATE = 7, KEY = 8, VALUE = 9, BEST = 10;
    localparam RUN = 0, DRAIN = 1, SHIFT_UP = 2, ROOT = 3, DIVIDE = 4, LIST = 5;
    localparam [14*64-1:0] FALLS = 896'h8066072833212886121e289022a08c023628f1242892364f3956a5c298ae6969c0676e9f7284ba2ee92da67ea14aa26affaddebf0b1aece7b592de2b98aee4bd9afeac1c30f7c60320aca57322cec7441d34b566d7eb691dca77c3e17b8fbe66ba3beb77b81f09fccff5e3e24fb47f80;        // 127 * 128 / 2^(i / 64)
    localparam [8*256-1:0] DIPS = 2048'h10101020202020202020202020202020202020202020303030303030303030303030304040404040404040405050505050505050606060606060707070707070808080809090909090a0a0a0a0b0b0b0c0c0c0d0d0d0e0e0e0f0f0f10101111111212131314141515161617171818191a1a1b1c1c1d1e1e1f2020212223242425262728292a2b2c2d2e2f3031323334353637393a3b3c3d3f404143444547484a4b4c4e4f5152545557585a5c5d5f6062636567686a6b6d6f707273757678797b7c7e7f8082838485868788898a8b8c8c8d8d8e8e8e8f8f8e8e8e8d8d8c8b8a8988868583817f7c7a7774716e6a67635f5a56514c46413b352f28211a130c04;
    genvar i;

    // 1. The plan.
    reg  [3:0]    job;
    reg  [2:0]    state;
    reg  [4:0]    count;
    reg  [11:0]   left, all_rows;          // rows to read
    reg  [1:0]    beat;                    // ticks for the same row
    reg  [A-1:0]  at_1, at_2, start_1;
    reg           odd;                     // TURN: a row of angles is for two rows
    reg           second_pass;             // SHARES: first find the best, then compare with it
    reg           list_new;
    reg  [7:0]    word;
    reg  [16:0]   factor;
    reg  [5:0]    shift;
    wire          two = job == ADD || job == TURN || job == GATE;
    wire [1:0]    last_beat = two ? 2'd1 : job == KEY ? 2'd3 : 2'd0;
    wire          run = active && state == RUN && job != BEST;
    wire          next_scores;             // BEST reads when it is ready
    assign read = (run && (beat == 0 || two)) || next_scores;
    assign read_at = two && beat[0] ? at_2 : at_1;
    // What was remembered.
    reg  [16:0]   ratio;
    reg  [4:0]    more;
    reg  [31:0]   top;                     // all bits that a GATE needed
    reg  [4:0]    fit;
    always @* begin : how_many_bits
        integer k;
        fit = 5'd0;
        for (k = 7; k < 32; k = k + 1) if (top[k]) fit = k - 6;
    end
    wire [5:0]    less = by_ratio ? {1'b0, more} : {1'b0, fit};
    wire [11:0]   rows_so_far = {6'd0, word_now[7:2]} + 12'd1;

    // Without a job everything here sleeps. After a job the last numbers still have to arrive.
    reg  [1:0]    tail;
    wire          up = awake && (reset || start || active || tail != 0);
    always @(posedge clk) if (up) tail <= reset ? 2'b11 : {tail[0], active};

    // 2. The way of the numbers.
    reg           got, got_last, got_odd;
    reg  [1:0]    got_beat;
    reg  [127:0]  first;                   // of two rows
    reg  [63:0]   sines;
    reg           sine_next;
    reg           on_h, sine_h, last_h;
    reg           on_2, on_3, on_4, on_5, on_6, on_7, last_2, last_3, last_4, last_5, last_6, last_7, sine_2, sine_3;
    wire          load_two = got && got_beat == 1;
    reg           x_new, x_new_2, x_new_3; // there is something to pass on
    always @(posedge clk) if (up) {x_new_3, x_new_2, x_new} <= reset ? 3'b000 : {x_new_2, x_new, load_two && job == ADD};
    wire          load = got && !(job == KEY || job == VALUE || job == BEST) && !(job == SHARES && !second_pass)
                         && (job == TURN || job == GATE ? got_beat == 1 : got_beat == 0);
    wire [63:0]   angles = got_odd ? numbers[127:64] : numbers[63:0];
    reg  signed [31:0] best_so_far, best_a, best_b, best_c;
    reg           best_1, best_2, best_3;
    reg           some_b;                  // whether best_b is real
    wire [1:0]    last_lane = word[1:0];
    wire [3:0]    real_ones = got_last ? (4'b0001 << last_lane) | ((4'b0001 << last_lane) - 4'b0001) : 4'b1111;
    wire [34:0]   square [0:3];
    reg  [23:0]   squares;
    reg  [12:0]   high_a, high_b;
    reg  [35:0]   two_a, two_b;
    reg           two_on, squares_on, upper_on, carry;
    reg  [13:0]   upper;
    wire [7:0]    share [0:3];
    wire [31:0]   bits_used [0:3];
    reg  [7:0]    out_bytes [0:3];
    reg  [31:0]   out_wide [0:3];
    wire          to_bytes = job == FIT || job == TURN || job == SHARES;
    reg  [1:0]    lane;                    // which word gets the next 4 bytes
    reg  [A-1:0]  to;
    wire [31:0]   four_bytes = {out_bytes[3], out_bytes[2], out_bytes[1], out_bytes[0]};
    generate
        for (i = 0; i < 4; i = i + 1) begin : line
            wire signed [31:0] number = numbers[32*i +: 32];
            wire signed [31:0] other = first[32*(i ^ 1) +: 32];
            reg  signed [31:0] a, x, x_2, x_3, x_4;
            reg  signed [17:0] b;
            reg  signed [33:0] high;       // two halves of a multiplication, for a faster clock
            reg  signed [34:0] low;
            wire signed [33:0] upper_half = high + (low >>> 16);
            reg  signed [49:0] product, total, shifted, value;
            reg                round;
            wire signed [49:0] all_shifted = total >>> shift;
            wire [50:0]        with_last = {total, 1'b0} >> shift;     // the last bit that falls off
            always @(posedge clk) begin
                if (load) begin
                    a <= job == TURN ? first[32*i +: 32] : job == SHARES ? best_so_far - number : number;
                    b <= job == TURN ? {{2{angles[32*(i / 2) + 15]}}, angles[32*(i / 2) +: 16]}
                         : job == LENGTH ? number[17:0] : job == GATE ? first[32*i +: 18] : {1'b0, factor};
                end else if (sine_next) begin
                    a <= other;
                    b <= {{2{sines[32*(i / 2) + 31]}}, sines[32*(i / 2) + 16 +: 16]};
                end
                if (load_two && job == ADD) x <= number;
                if (x_new) x_2 <= x;
                if (x_new_2) x_3 <= x_2;
                if (x_new_3) x_4 <= x_3;
                if (on_2) high <= $signed(a[31:16]) * b;
                if (on_2) low <= $signed({1'b0, a[15:0]}) * b;
                if (on_h) product <= {upper_half, low[15:0]};
                if (on_3) total <= !sine_3 ? product : i % 2 == 0 ? $signed(total[34:0]) - $signed(product[34:0])
                                                                  : $signed(total[34:0]) + $signed(product[34:0]);
                if (on_4) {shifted, round} <= {all_shifted, with_last[0]};
                if (on_5) value <= shifted + $signed({1'b0, round});
            end
            // The job's own step.
            reg  signed [49:0] result;
            reg  [9:0]    dip;
            reg  [13:0]   fall;
            reg  [3:0]    halves;
            // Only numbers below 2^14 have a dip. And if a number is made to fit in 18 bits later, it is
            // enough to add with 21 bits.
            wire [13:0]   size = value[49] ? -value[13:0] : value[13:0];
            wire          has_dip = value[49:14] == 0 || (&value[49:14] && value[13:0] != 0);
            wire signed [20:0] near = value[49:19] == 0 || &value[49:19] ? value[20:0] : {{2{value[49]}}, {19{!value[49]}}};
            always @(posedge clk) if (on_6) begin
                if (job == ADD) result <= near + $signed(x_4[17:0]);
                else if (job == GLOW) result <= value[49] ? 21'sd0 : near;
                else result <= value;
                dip <= has_dip ? {DIPS[8*size[13:6] +: 8], 2'b00} : 10'd0;
                fall <= FALLS[14*value[5:0] +: 14];
                halves <= value[49:9] != 0 ? 4'd8 : {1'b0, value[8:6]};
            end
            wire signed [21:0] below = $signed(result[20:0]) - $signed({1'b0, dip});
            wire signed [31:0] curved = job == GLOW ? below : $signed(result[31:0]);
            wire          fits_18 = curved[21:17] == 0 || &curved[21:17];
            wire          fits_8 = result[49:7] == 0 || &result[49:7];
            wire [14:0]   falling = fall + (15'd64 << halves[2:0]);
            wire [14:0]   fallen = falling >> halves[2:0];
            assign share[i] = halves[3] || (last_7 && i > last_lane) ? 8'd0 : fallen[14:7];
            always @(posedge clk) if (on_7) begin
                out_bytes[i] <= job == SHARES ? share[i] : fits_8 ? result[7:0] : {result[49], {7{!result[49]}}};
                out_wide[i] <= (job == ADD || job == GLOW) && !fits_18 ? {{15{curved[21]}}, {17{!curved[21]}}} : curved;
            end
            assign square[i] = product[34:0];
            assign bits_used[i] = out_wide[i] ^ {32{out_wide[i][31]}};
        end
    endgenerate

    // 3. One over a sum, or over its root.
    reg  [45:0]   sum;
    reg  [15:0]   root;                    // or the number to divide by
    reg  [17:0]   rest;
    wire [19:0]   root_rest = {rest, sum[45:44]};
    wire [19:0]   root_try = {2'b00, root, 2'b01};
    wire          root_fits = root_rest >= root_try;
    wire          fits_in = rest >= {2'b00, root};
    wire [17:0]   smaller = rest - {2'b00, root};

    // 4. The best 8 scores.
    reg  signed [31:0] scores [0:7];
    reg  [14:0]   names [0:7];
    reg  [7:0]    filled;
    reg           here, waiting;           // scores to look at; more of them behind
    reg  [3:0]    to_see;
    reg  [127:0]  four;
    reg  [14:0]   four_at, next_at;        // their names
    reg           new_one;
    reg  signed [31:0] new_score;
    reg  [14:0]   new_name;
    wire [3:0]    better;
    wire [1:0]    which = better[0] ? 2'd0 : better[1] ? 2'd1 : better[2] ? 2'd2 : 2'd3;
    wire          seen_all = !here || (better == 0 && !new_one);
    wire          best_run = active && state == RUN && job == BEST;
    assign next_scores = best_run && left != 0 && (!waiting || seen_all);
    wire [7:0]    above;                   // these stay where they are
    generate
        for (i = 0; i < 4; i = i + 1) begin : look
            assign better[i] = to_see[i] && !new_one && (!filled[7] || $signed(four[32*i +: 32]) > scores[7]);
        end
        for (i = 0; i < 8; i = i + 1) begin : one_of_best
            assign above[i] = filled[i] && scores[i] >= new_score;
            always @(posedge clk) begin
                if (new_one && !above[i]) begin
                    if (i == 0 || above[i == 0 ? 0 : i - 1]) {scores[i], names[i]} <= {new_score, new_name};
                    else {scores[i], names[i]} <= {scores[i == 0 ? 0 : i - 1], names[i == 0 ? 0 : i - 1]};
                    filled[i] <= i == 0 || filled[i == 0 ? 0 : i - 1];
                end
                if (list_new) filled[i] <= 1'b0;
            end
        end
    endgenerate
    always @(posedge clk) if (up) begin
        if (list_new) next_at <= 15'd0;
        if (best_run) begin
            waiting <= next_scores || (waiting && !seen_all);
            new_one <= better != 0;
            if (better != 0) begin
                new_score <= four[32*which +: 32];
                new_name <= four_at + which;
                to_see <= to_see & ~(4'b0001 << which);
            end
            if (seen_all) begin
                here <= waiting;
                if (waiting) begin
                    {four, four_at} <= {numbers, next_at};
                    to_see <= 4'b1111;
                    next_at <= next_at + 15'd4;
                end
            end
        end
        if (reset || start) {waiting, here, new_one, to_see} <= 7'd0;
    end

    // 5. Saving.
    reg  [127:0]  list_row;
    generate
        for (i = 0; i < 4; i = i + 1) begin : out
            always @(posedge clk) if (active && state == LIST) list_row[32*i +: 32] <= count[1] ? {17'd0, names[4*count[0] + i]} : scores[4*count[0] + i];
            assign saved[32*i +: 32] = job == BEST ? list_row[32*i +: 32] : to_bytes ? four_bytes : out_wide[i];
        end
    endgenerate
    // A key has 4 bytes in each row of the weights memory, one for each lane. 16 words share a row.
    // A value has 16 bytes in a row, and belongs to one lane.
    wire [9:0]    key_rows = rows[9:0] + 10'd1;
    reg  [W-1:0]  keep_next;
    integer q, n;
    wire          keeps = active && ((got && (job == KEY || job == VALUE)) || (job == KEY && got_beat != 0));

    always @(posedge clk) if (up) begin
        list_new <= start && new_job == BEST && anew;
        got <= read;
        got_beat <= beat;
        got_last <= left == 1;
        got_odd <= odd;
        if (got && got_beat == 0) first <= numbers;
        if (load && job == TURN) sines <= angles;
        sine_next <= load && job == TURN;
        {on_2, sine_2, last_2} <= {load || sine_next, sine_next, got_last};
        {on_h, sine_h, last_h} <= {on_2, sine_2, last_2};
        {on_3, sine_3, last_3} <= {on_h, sine_h, last_h};
        {on_4, last_4} <= {on_3 && (job != TURN || sine_3) && job != LENGTH, last_3};
        {on_5, last_5} <= {on_4, last_4};
        {on_6, last_6} <= {on_5, last_5};
        {on_7, last_7} <= {on_6, last_6};
        save <= !on_7 ? 4'd0 : to_bytes ? 4'b0001 << lane : 4'b1111;
        if (on_7) begin
            save_at <= to;
            lane <= lane + 2'd1;
            if (!to_bytes || lane == 3) to <= to + 1'b1;
        end
        if (save != 0 && job == GATE) top <= top | bits_used[0] | bits_used[1] | bits_used[2] | bits_used[3];

        // The best score of all words so far.
        {best_3, best_2, best_1} <= {best_2, best_1, got && job == SHARES && !second_pass};
        if (got && job == SHARES && !second_pass) begin
            best_a <= real_ones[1] && $signed(numbers[63:32]) > $signed(numbers[31:0]) ? numbers[63:32] : numbers[31:0];
            best_b <= real_ones[3] && $signed(numbers[127:96]) > $signed(numbers[95:64]) ? numbers[127:96] : numbers[95:64];
            some_b <= real_ones[2];
        end
        if (best_1) best_c <= some_b && best_b > best_a ? best_b : best_a;
        if (best_2 && best_c > best_so_far) best_so_far <= best_c;

        // Sums, for the ratio.
        if (on_3 && job == LENGTH) begin
            two_a <= {1'b0, square[0]} + square[1];
            two_b <= {1'b0, square[2]} + square[3];
        end
        if (two_on) begin
            squares <= {1'b0, two_a[22:0]} + two_b[22:0];      // the higher half one tick later
            {high_a, high_b} <= {two_a[35:23], two_b[35:23]};
        end
        {squares_on, two_on} <= {two_on, on_3 && job == LENGTH};
        if (squares_on) {carry, sum[22:0]} <= sum[22:0] + squares[22:0];
        upper_on <= squares_on;
        if (squares_on) upper <= {1'b0, high_a} + high_b + squares[23];
        if (upper_on) sum[45:23] <= sum[45:23] + upper + carry;
        if (save != 0 && job == SHARES) sum[45:30] <= sum[45:30] + out_bytes[0] + out_bytes[1] + out_bytes[2] + out_bytes[3];

        // Keys and values.
        // Only while it works: before its first job, nobody knows what "job" is.
        keep <= keeps;
        if (keeps) for (q = 0; q < 4; q = q + 1)
            for (n = 0; n < 16; n = n + 1) begin
                kept[128*q + 8*n +: 8] <= job == KEY ? numbers[32*got_beat + 8*q +: 8] : numbers[8*n +: 8];
                kept_bytes[16*q + n] <= job == KEY ? n == word[3:0] : q == word[1:0];
            end
        if (keep) keep_at <= keep_at + keep_next;

        if (active) case (state)
            RUN: if (job == BEST) begin
                if (next_scores) {left, at_1} <= {left - 12'd1, at_1 + 1'b1};
                if (left == 0 && !waiting && seen_all) {state, count} <= {LIST[2:0], 5'd0};
            end else if (beat != last_beat) beat <= beat + 2'd1;
            else begin
                beat <= 2'd0;
                left <= left - 12'd1;
                at_1 <= at_1 + 1'b1;
                if (job != TURN || odd) at_2 <= at_2 + 1'b1;
                odd <= !odd;
                if (left == 1) {state, count} <= {DRAIN[2:0], 5'd0};
            end
            DRAIN: begin
                count <= count + 5'd1;
                if (count == 9) begin
                    count <= 5'd0;
                    if (job == SHARES && !second_pass) begin
                        second_pass <= 1'b1;
                        state <= RUN;
                        {left, at_1} <= {all_rows, start_1};
                    end else if (job == SHARES || job == LENGTH) begin
                        state <= SHIFT_UP;
                        more <= 5'd0;
                        ratio <= 17'd0;
                    end else active <= 1'b0;
                end
            end
            SHIFT_UP: begin                // until the highest bits are used
                {rest, root} <= {18'd0, sum[45:30]};
                if (sum == 0) active <= 1'b0;
                else if (sum[45] || (job == LENGTH && sum[44])) begin
                    if (job == LENGTH) root <= 16'd0;
                    else rest <= 18'h8000;
                    state <= job == LENGTH ? ROOT : DIVIDE;
                end else begin
                    sum <= job == LENGTH ? sum << 2 : sum << 1;
                    more <= more + 5'd1;
                end
            end
            ROOT: begin                    // two bits of the sum give one bit of its root
                sum <= sum << 2;
                rest <= root_fits ? root_rest - root_try : root_rest;
                root <= {root[14:0], root_fits};
                count <= count + 5'd1;
                if (count == 15) begin
                    {state, count} <= {DIVIDE[2:0], 5'd0};
                    rest <= 18'h8000;
                end
            end
            DIVIDE: begin
                ratio <= {ratio[15:0], fits_in};
                rest <= (fits_in ? smaller : rest) << 1;
                count <= count + 5'd1;
                if (count == 16) active <= 1'b0;
            end
            default: begin                 // LIST: 8 scores, then their names
                count <= count + 5'd1;
                save <= count < 4 ? 4'b1111 : 4'd0;
                save_at <= to;
                to <= to + 1'b1;
                if (count == 4) active <= 1'b0;
            end
        endcase
        if (start) begin
            {active, state, beat, odd, second_pass, count, lane} <= {1'b1, RUN[2:0], 2'd0, 1'b0, 1'b0, 5'd0, 2'd0};
            {job, word} <= {new_job, word_now};
            {left, all_rows} <= {2{new_job == SHARES ? rows_so_far : new_job == KEY || new_job == VALUE ? {2'b00, rows[11:2]} : rows}};
            {at_1, start_1, at_2, to} <= {from_1, from_1, new_job == ADD ? to_3 : from_2, to_3};
            factor <= by_ratio ? ratio : by_fitting && new_job != ADD ? 17'd1 : scale_m;
            shift <= by_fitting && new_job != ADD ? {1'b0, fit} : !by_ratio && !by_fitting ? scale_s : scale_s > less ? scale_s - less : 6'd0;
            if (new_job == GATE) top <= 32'd0;
            if (new_job == LENGTH || new_job == SHARES) sum <= 46'd0;
            best_so_far <= 32'h80000000;
            keep_at <= story_at + 1'b1 + (new_job == KEY ? word_now[7:4] * key_rows : {4'd0, word_now[7:2]});
            keep_next <= new_job == KEY ? 1 : 65;
        end
        if (reset) {active, got, on_2, on_h, on_3, on_4, on_5, on_6, on_7, save, keep, squares_on, sine_next, best_1, best_2, best_3, two_on, upper_on, ratio, more, top} <= 0;
    end
endmodule
