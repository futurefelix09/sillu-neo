// Our own small RISC-V processor. It knows the whole basic instruction set
// (RV32I), and does one instruction at a time, in two steps:
//
//   FETCH    take the instruction, and read the two registers it needs
//   EXECUTE  calculate, use memory if needed, and save the result
//
// While it executes, it already asks memory for the next instruction. Jobs
// share parts where they can: one adder finds every address, and one shifter
// shifts both ways.
//
// It stops, with "stuck" on, at an instruction it does not know, a badly placed
// address, or ECALL / EBREAK. It has no interrupts. Keep reset on for at least
// 2 ticks: it uses them to put 0 in register 0.
module processor (
    input  wire        clk,
    input  wire        reset,
    output reg         stuck,

    // Memory: keeps "valid" on until "ready" answers, at least 1 tick later.
    output wire        valid,
    input  wire        ready,
    output wire [31:0] address,            // always a multiple of 4
    output wire [31:0] data_out,
    output wire [3:0]  write_bytes,        // which bytes to write; 0 means read
    input  wire [31:0] data_in,

    // The same request, known earlier in the tick. This allows a faster clock.
    output wire        fetching,           // it wants an instruction, not data
    output wire [31:0] data_address        // if not, this is the address
);
    reg        execute;                    // 0 = FETCH, 1 = EXECUTE
    reg [31:2] pc;                         // address of the current instruction
    reg [31:0] instruction;
    reg [31:0] registers [0:31];
    reg [31:0] left, right;                // the two registers it needs

    // Take the instruction apart.
    wire [4:0] kind = instruction[6:2];
    wire [2:0] f3 = instruction[14:12];
    wire [6:0] f7 = instruction[31:25];
    wire [4:0] to = instruction[11:7];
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
    wire is_shift    = f3[1:0] == 1;
    wire plain = f7 == 0;
    wire other = f7 == 7'h20 && (f3 == 5 || (f3 == 0 && is_register));
    wire known = instruction[1:0] == 3
                 && (is_lui || is_auipc || is_jal
                     || ((is_jalr || is_fence) && f3 == 0)
                     || (is_branch && f3[2:1] != 1)
                     || (is_load && f3 != 3 && f3[2:1] != 3)
                     || (is_store && f3 < 3)
                     || (is_number && (!is_shift || plain || other))
                     || (is_register && (plain || other)));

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

    // One adder for every address: jumps, loads, stores and AUIPC.
    wire from_pc = is_branch || is_jal || is_auipc;
    wire [31:0] place = (from_pc ? {pc, 2'b00} : left) + number;

    // Add, subtract and compare, also with one adder.
    wire [31:0] second = is_register || is_branch ? right : number;
    wire subtract = is_branch || f3[1] || (is_register && f7[5]);
    wire [32:0] sum = {1'b0, left} + {1'b0, second ^ {32{subtract}}} + {32'd0, subtract};
    wire is_unsigned = is_branch ? f3[1] : f3[0];
    wire less = left[31] == second[31] ? !sum[32]
              : is_unsigned ? second[31] : left[31];
    wire equal = left == right;

    // One shifter, which only shifts right. To shift left, flip the number
    // around before and after.
    wire go_left = !f3[2];
    wire [31:0] flipped, shifted, unflipped;
    genvar i;
    generate
        for (i = 0; i < 32; i = i + 1) begin : flip
            assign flipped[i] = go_left ? left[31 - i] : left[i];
            assign unflipped[i] = go_left ? shifted[31 - i] : shifted[i];
        end
    endgenerate
    assign shifted = $signed({f7[5] && left[31] && !go_left, flipped}) >>> second[4:0];

    reg [31:0] result;
    always @*
        case (f3)
            3'd0: result = sum[31:0];
            3'd1, 3'd5: result = unflipped;
            3'd2, 3'd3: result = {31'd0, less};
            3'd4: result = left ^ second;
            3'd6: result = left | second;
            default: result = left & second;
        endcase

    // Choose the next instruction.
    wire jump = is_jal || is_jalr
                || (is_branch && (f3[2] ? less : equal) != f3[0]);
    wire [31:2] after = pc + 30'd1;
    wire [31:2] next_pc = jump ? place[31:2] : after;

    // Loads and stores: words, halves (2 bytes) and single bytes.
    wire use_memory = is_load || is_store;
    wire bad_data = use_memory && ((f3[1] && place[1:0] != 0) || (f3[0] && place[0]));
    wire good = known && !bad_data && !(jump && place[1]);
    wire [7:0] low = place[1] ? (place[0] ? data_in[31:24] : data_in[23:16])
                              : (place[0] ? data_in[15:8]  : data_in[7:0]);
    wire [7:0] high = place[1] ? data_in[31:24] : data_in[15:8];
    wire fill = !f3[2] && (f3[0] ? high[7] : low[7]);
    wire [31:0] loaded = {f3[1] ? data_in[31:16] : {16{fill}},
                          f3[1:0] == 0 ? {8{fill}} : high, low};

    assign data_out = {f3[1] ? right[31:24] : f3[0] ? right[15:8] : right[7:0],
                       f3[1] ? right[23:16] : right[7:0],
                       f3[1:0] == 0 ? right[7:0] : right[15:8], right[7:0]};
    assign write_bytes = !(execute && is_store) ? 4'b0000
                       : f3[1] ? 4'b1111
                       : f3[0] ? {{2{place[1]}}, {2{!place[1]}}} : 4'b0001 << place[1:0];

    // Fetching starts early, except when memory is busy with a load or store.
    // (A jump to a bad address asks once, and then the processor stops.)
    assign valid = !stuck && !reset && (!execute || (known && !bad_data));
    assign fetching = !(execute && use_memory);
    assign data_address = {place[31:2], 2'b00};
    assign address = {!execute ? pc : use_memory ? place[31:2] : next_pc, 2'b00};
    wire finish = execute && good && (!use_memory || ready);

    // Save a result in a register. Register 0 is always 0.
    // (A jump to a bad address also saves. That does not matter, because it stops.)
    wire save = execute && known && (!use_memory || ready) && to != 0 && !(is_branch || is_store || is_fence);
    wire [31:0] to_save = is_load ? loaded
                        : is_lui ? number : is_auipc ? place
                        : is_jal || is_jalr ? {after, 2'b00} : result;
    always @(posedge clk)
        if (reset || save) registers[to] <= to_save;

    always @(posedge clk) begin
        if (reset) begin
            execute <= 1'b0;
            pc <= 30'd0;
            stuck <= 1'b0;
            instruction <= 32'h00000037;   // "put 0 in register 0"
        end else if (!execute) begin
            if (ready) begin
                instruction <= data_in;
                left  <= registers[data_in[19:15]];
                right <= registers[data_in[24:20]];
                execute <= 1'b1;
            end
        end else if (!good)
            stuck <= 1'b1;
        else if (finish) begin
            pc <= next_pc;
            execute <= 1'b0;
        end
    end
endmodule
