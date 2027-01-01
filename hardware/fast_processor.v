// The fast processor of Sillu Neo. It knows the same instructions as processor.v (RV32I),
// and it can multiply (MUL). It works like an assembly line with four stations:
//
//   FETCH    ask memory for an instruction
//   READ     take it apart, and read the two registers it needs
//   EXECUTE  calculate, jump, or ask memory for data
//   SAVE     save the result in a register, or talk to the other parts of the chip
//
// Each instruction moves to the next station in every tick, so one can finish per tick.
// It takes longer only in these cases:
//   1 tick more    a jump: the instruction after it was fetched for nothing
//   1 tick more    the instruction after a load or MUL needs its result
//   as needed      another part of the chip has not answered yet
//
// An instruction often needs a result that is not in its register yet. Then READ takes it
// straight from EXECUTE or SAVE.
//
// It stops, with "stuck" on, at an instruction it does not know, a badly placed address, or
// ECALL / EBREAK. It has no interrupts. A program must not change its own instructions.
module fast_processor (
    input  wire        clk,
    input  wire        reset,
    output reg         stuck,

    // Its own memory (addresses that begin with hex digit 0) answers one tick later. It has
    // one door for instructions, and one for data.
    output wire        fetch,
    output wire [31:2] fetch_address,
    input  wire [31:0] instruction,        // keeps the last one until the next "fetch"
    output wire        own_use,
    output wire [3:0]  own_write,          // which bytes to write; 0 means read
    output wire [31:2] own_address,
    output wire [31:0] own_data_out,
    input  wire [31:0] own_data_in,

    // All other addresses. These stay the same until "done". When reading, the answer
    // has to be there in the same tick as "done".
    output reg         outside,
    output reg  [3:0]  outside_write,
    output reg  [31:0] outside_address,
    output reg  [31:0] outside_data_out,
    input  wire        outside_done,
    input  wire [31:0] outside_data_in
);
    wire freeze = outside && !outside_done;   // everybody waits
    wire go = !freeze && !stuck;
    wire stall;                               // only FETCH and READ wait, for a result
    wire jump;                                // EXECUTE goes somewhere else
    wire [31:0] to_place;

    // ---- FETCH ----

    reg         have;                      // there is an instruction at READ
    reg  [31:2] pc;                        // and this is its address
    wire [31:2] after = pc + 30'd1;
    assign fetch = !reset && go && !stall;
    assign fetch_address = jump ? to_place[31:2] : after;
    always @(posedge clk)
        if (reset) begin
            have <= 0;
            pc <= ~30'd0;                  // so the first one is 0
        end else if (fetch) begin
            have <= 1;
            pc <= fetch_address;
        end

    // ---- READ ----

    wire [4:0] kind = instruction[6:2];
    wire [2:0] f3 = instruction[14:12];
    wire [6:0] f7 = instruction[31:25];
    wire is_lui      = kind == 5'h0d;
    wire is_auipc    = kind == 5'h05;
    wire is_jal      = kind == 5'h1b;
    wire is_jalr     = kind == 5'h19;
    wire is_branch   = kind == 5'h18;
    wire is_load     = kind == 5'h00;
    wire is_store    = kind == 5'h08;
    wire is_number   = kind == 5'h04;
    wire is_register = kind == 5'h0c;
    wire is_fence    = kind == 5'h03;      // nothing to do here
    wire is_mul      = is_register && f7 == 1 && f3 == 0;
    wire plain = f7 == 0;
    wire other = f7 == 7'h20 && (f3 == 5 || (f3 == 0 && is_register));
    wire known = instruction[1:0] == 3
                 && (is_lui || is_auipc || is_jal
                     || ((is_jalr || is_fence) && f3 == 0)
                     || (is_branch && f3[2:1] != 1)
                     || (is_load && f3 != 3 && f3[2:1] != 3)
                     || (is_store && f3 < 3)
                     || (is_number && (f3[1:0] != 1 || plain || other))
                     || (is_register && (plain || other || is_mul)));

    // The number inside the instruction. Each kind stores it differently.
    wire sign = instruction[31];
    wire big = is_lui || is_auipc;
    wire [31:0] number;
    assign number[31:20] = big ? instruction[31:20] : {12{sign}};
    assign number[19:12] = big || is_jal ? instruction[19:12] : {8{sign}};
    assign number[11]    = big ? 1'b0 : is_jal ? instruction[20]
                         : is_branch ? instruction[7] : sign;
    assign number[10:5]  = big ? 6'd0 : instruction[30:25];
    assign number[4:1]   = big ? 4'd0 : is_branch || is_store ? instruction[11:8]
                                                              : instruction[24:21];
    assign number[0]     = is_store ? instruction[7]
                         : !(big || is_jal || is_branch) && instruction[20];

    // The two registers, or a newer value from further down the line. EXECUTE is the newest.
    wire [4:0] one = instruction[19:15], two = instruction[24:20];
    wire needs_one = !(big || is_jal), needs_two = is_register || is_branch || is_store;
    reg [31:0] registers [0:31];
    reg        x_save, s_save;             // these stations will save in register...
    reg [4:0]  x_to, s_to;
    wire [31:0] x_result, s_result;
    wire [31:0] value_one = x_save && x_to == one ? x_result
                          : s_save && s_to == one ? s_result : registers[one];
    wire [31:0] value_two = x_save && x_to == two ? x_result
                          : s_save && s_to == two ? s_result : registers[two];

    // What EXECUTE gets.
    reg        x_on;                       // there is an instruction
    reg        x_known, x_jump, x_jalr, x_branch, x_load, x_store, x_mul, x_link, x_place;
    reg        x_subtract, x_unsigned, x_keep_sign;
    reg [2:0]  x_f3;
    reg [31:0] left, right, x_number;
    reg [31:0] target;                     // where a jump goes. Also the answer of LUI and AUIPC

    assign stall = have && x_save && (x_load || x_mul)
                   && ((needs_one && x_to == one) || (needs_two && x_to == two));
    always @(posedge clk)
        if (reset) {x_on, x_save} <= 0;
        else if (go) begin
            x_on <= have && !stall && !jump;
            x_save <= have && !stall && !jump && known && instruction[11:7] != 0
                      && !(is_branch || is_store || is_fence);
            if (have) begin                // if READ waits, x_on is 0 and these mean nothing
                x_known <= known;
                x_jump <= is_jal || is_jalr;
                x_jalr <= is_jalr;
                x_branch <= is_branch;
                x_load <= is_load;
                x_store <= is_store;
                x_mul <= is_mul;
                x_link <= is_jal || is_jalr;
                x_place <= big;
                x_subtract <= is_branch || f3[1] || (is_register && f7[5]);
                x_unsigned <= is_branch ? f3[1] : f3[0];
                x_keep_sign <= f7[5];
                x_f3 <= f3;
                x_to <= instruction[11:7];
                x_number <= number;
                left <= value_one;
                right <= needs_two ? value_two : number;
                target <= (is_lui ? 32'd0 : {pc, 2'b00}) + number;
            end
        end

    // ---- EXECUTE ----

    // Add, subtract and compare with one adder.
    wire [32:0] sum = {1'b0, left} + {1'b0, right ^ {32{x_subtract}}} + {32'd0, x_subtract};
    wire less = left[31] == right[31] ? !sum[32] : x_unsigned ? right[31] : left[31];
    wire equal = left == right;

    // One shifter, which only shifts right. To shift left, flip the number around before
    // and after.
    wire go_left = !x_f3[2];
    wire [31:0] flipped, shifted, unflipped;
    genvar i;
    generate
        for (i = 0; i < 32; i = i + 1) begin : flip
            assign flipped[i] = go_left ? left[31 - i] : left[i];
            assign unflipped[i] = go_left ? shifted[31 - i] : shifted[i];
        end
    endgenerate
    assign shifted = $signed({x_keep_sign && left[31] && !go_left, flipped}) >>> right[4:0];

    reg [31:0] result;
    always @*
        case (x_f3)
            3'd0: result = sum[31:0];
            3'd1, 3'd5: result = unflipped;
            3'd2, 3'd3: result = {31'd0, less};
            3'd4: result = left ^ right;
            3'd6: result = left | right;
            default: result = left & right;
        endcase
    // After a jump instruction, READ always holds the next one: its address is the way back.
    assign x_result = x_link ? {pc, 2'b00} : x_place ? target : result;

    // Loads, stores and JALR use an address that is a register plus a number.
    wire [31:0] place = left + x_number;
    wire bad_place = (x_f3[1] && place[1:0] != 0) || (x_f3[0] && place[0]);
    assign to_place = x_jalr ? place : target;
    wire wants_jump = x_jump || (x_branch && (x_f3[2] ? less : equal) != x_f3[0]);
    wire good = x_known && !((x_load || x_store) && bad_place) && !(wants_jump && to_place[1]);
    assign jump = x_on && wants_jump;

    // Bytes and halves (2 bytes) are written to every place where they could belong.
    wire [31:0] bytes_out = {x_f3[1] ? right[31:24] : x_f3[0] ? right[15:8] : right[7:0],
                             x_f3[1] ? right[23:16] : right[7:0],
                             x_f3[1:0] == 0 ? right[7:0] : right[15:8], right[7:0]};
    wire [3:0] bytes = !x_store ? 4'b0000 : x_f3[1] ? 4'b1111
                     : x_f3[0] ? {{2{place[1]}}, {2{!place[1]}}} : 4'b0001 << place[1:0];
    wire use_memory = x_on && x_known && !bad_place && (x_load || x_store);
    wire is_own = place[31:28] == 0;
    assign own_use = !reset && go && use_memory;    // looking too often does no harm
    assign own_write = is_own ? bytes : 4'b0000;
    assign own_address = place[31:2];
    assign own_data_out = bytes_out;

    // ---- SAVE ----

    reg        s_load, s_mul;
    reg [1:0]  s_place;
    reg [2:0]  s_f3;
    reg [31:0] s_value;
    reg [31:0] low_low;                    // three small products make one of 32 bits
    reg [15:0] high_low, low_high;
    always @(posedge clk)
        if (reset) begin                   // put 0 in register 0, which stays 0
            {outside, s_load, s_mul, stuck} <= 0;
            {s_to, s_value} <= 0;
            s_save <= 1;
        end else if (go) begin
            stuck <= x_on && !good;
            outside <= use_memory && !is_own;
            s_save <= x_save;              // after a mistake it stops, so nobody sees that
            if (x_on) begin
                s_load <= x_load;
                s_mul <= x_mul;
                s_to <= x_to;
                s_f3 <= x_f3;
                s_place <= place[1:0];
                if (!x_load && !x_mul) s_value <= x_result;
            end
            if (use_memory && !is_own) begin
                outside_write <= bytes;
                outside_address <= place;
                outside_data_out <= bytes_out;
            end
            if (x_on && x_mul) begin
                low_low <= left[15:0] * right[15:0];
                high_low <= left[31:16] * right[15:0];
                low_high <= left[15:0] * right[31:16];
            end
        end

    // Take the right bytes out of the word that was loaded.
    wire [31:0] word = outside ? outside_data_in : own_data_in;
    wire [7:0] low = s_place[1] ? (s_place[0] ? word[31:24] : word[23:16])
                                : (s_place[0] ? word[15:8]  : word[7:0]);
    wire [7:0] high = s_place[1] ? word[31:24] : word[15:8];
    wire fill = !s_f3[2] && (s_f3[0] ? high[7] : low[7]);
    wire [31:0] loaded = {s_f3[1] ? word[31:16] : {16{fill}},
                          s_f3[1:0] == 0 ? {8{fill}} : high, low};
    wire [15:0] top_half = low_low[31:16] + high_low + low_high;
    assign s_result = s_load ? loaded : s_mul ? {top_half, low_low[15:0]} : s_value;
    always @(posedge clk)
        if (s_save && go) registers[s_to] <= s_result;
endmodule

// The processor's own memory, with two doors: one only reads instructions, and the other
// reads and writes data. It answers one tick after it is asked.
module own_memory #(
    parameter integer WORDS = 1024,        // 32 bits each
    parameter FILE = ""                    // starting contents, if any
) (
    input  wire                     clk,
    input  wire                     fetch,
    input  wire [$clog2(WORDS)-1:0] fetch_address,
    output reg  [31:0]              instruction,
    input  wire                     use_data,
    input  wire [3:0]               write,         // which bytes to write; 0 means read
    input  wire [$clog2(WORDS)-1:0] address,
    input  wire [31:0]              data_in,
    output reg  [31:0]              data_out
);
    reg [31:0] words [0:WORDS-1];
    generate
        if (FILE != "") begin : fill
            initial $readmemh(FILE, words);
        end
    endgenerate

    // Reading a byte in the same tick as it is written, at any of the doors, gives nothing
    // useful. Saying so (with x) allows one copy of the memory. Otherwise it would need two.
    integer i, k;
    always @(posedge clk) if (use_data) begin
        data_out <= words[address];
        for (i = 0; i < 4; i = i + 1) if (write[i]) begin
            words[address][8*i +: 8] <= data_in[8*i +: 8];
            data_out[8*i +: 8] <= 8'bx;
        end
    end
    always @(posedge clk) if (fetch) begin
        instruction <= words[fetch_address];
        for (k = 0; k < 4; k = k + 1)
            if (use_data && write[k] && address == fetch_address) instruction[8*k +: 8] <= 8'bx;
    end
endmodule
