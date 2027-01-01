// The command reader: reads a command, does it, and moves on.
//
// Commands are the same 32-bit numbers that chip/program.py makes:
//   4 bits: which command | 4 bits: which register | 24 bits: a signed value
//
// Reading a command takes 1 tick. Memory moves one row of N bytes per tick.
// Both memories answer one tick after they are asked, so the next address is
// always sent early and no tick is wasted.
module control #(
    parameter N = 4,
    parameter MEMORY_BYTES = 1024
) (
    input  wire              clk,
    input  wire              reset,
    input  wire              start,
    input  wire [31:0]       position,         // put in r7 at the start
    output wire              running,
    output reg               done,
    output reg               error,            // bad command or bad address
    output reg  [31:0]       ticks,

    output wire [15:0]       program_address,
    output wire              program_read,
    input  wire [31:0]       command,

    output reg  [31:0]       memory_address,
    output reg               memory_read,
    output wire              memory_write,     // never at a bad address
    output reg  [8*N-1:0]    memory_data,
    input  wire [8*N-1:0]    memory_out,

    output wire              load_a,
    output wire              load_b,
    output wire              load_bias,
    output wire              clear,
    output wire              step,
    output wire [7:0]        count_out,        // which row to load
    output wire [7:0]        step_count,       // which step of MUL. Known early in the tick
    output wire              one_pick,         // these four are for ONE
    output wire              one_slot,
    output reg  [$clog2(N)-1:0] one_lane,
    output reg               one_step,
    input  wire [32*N*N-1:0] totals
);
    localparam STOP = 0, SET = 1, ADD = 2, LOADA = 3, LOADB = 4, MUL = 5, SAVE = 6,
               LOOP = 7, SAVE8 = 8, SHIFT = 9, BIAS = 10, SWAP = 14,
               ONE = 15;
    localparam IDLE = 0, READ = 1, LOADING_A = 2, LOADING_B = 3, LOADING_BIAS = 4,
               MULTIPLYING = 5, SAVING = 6, SAVING_8 = 7, DOING_ONE = 8;

    reg [3:0]  state;
    reg [15:0] line;
    reg signed [31:0] registers [0:7];
    reg [4:0]  shift;
    reg [7:0]  count;                          // progress through a long command
    reg [1:0]  part;                           // which quarter of a row to save
    reg [31:0] address, row_step;

    // For the ONE command (explained below).
    reg [N-1:0]  waiting [0:1];                // numbers of A still to do
    reg          slot, fill_slot;              // slot in use, slot to fill next
    reg          got_a, got_b;                 // what memory is answering now
    reg [21:0]   words_left;
    reg [31:0]   b_place;

    wire [3:0] name = command[31:28];
    wire [2:0] r = command[26:24];
    wire signed [31:0] value = {{8{command[23]}}, command[23:0]};
    wire signed [31:0] chosen = registers[r];
    // Subtracting, comparing and then jumping would take too long for one tick. So we
    // already noted for each register, when it got its number, if a LOOP would jump.
    reg  again [0:7];
    wire jump = name == LOOP && again[r];
    wire signed [31:0] new_value = name == SET ? value : chosen + (name == LOOP ? -32'sd1 : value);
    wire [15:0] next_line = jump ? value[15:0] : line + 16'd1;

    wire known = name <= BIAS || name == SWAP || name == ONE;
    wire bad_command = !known || command[27]
                       || (name == SHIFT && (value < 0 || value > 31))
                       || (name == ONE && (value <= 0 || value[$clog2(N)-1:0] != 0));

    assign running = state != IDLE;
    assign program_address = state == IDLE ? 16'd0 : state == READ ? next_line : line;
    assign program_read = state == READ || (state == IDLE && start);
    assign load_a    = state == LOADING_A || got_a;
    assign load_b    = state == LOADING_B || got_b;
    assign load_bias = state == LOADING_BIAS;
    assign step      = state == MULTIPLYING;
    assign step_count = count;
    assign count_out = got_a ? {7'd0, fill_slot} : got_b ? 8'd0 : count;

    // ONE: read N numbers of A at a time. For each one that is not 0, read its
    // row of B; rows that would be multiplied by 0 are never read. The next N
    // numbers of A are fetched early, so there are two slots (rows of block A).
    wire [N-1:0] to_do = waiting[slot];
    wire         doing_one = state == DOING_ONE;
    wire         next_word = doing_one && to_do == 0 && words_left != 0;
    assign one_pick = doing_one && to_do != 0;
    assign one_slot = slot;
    wire [N-1:0] not_zero;
    genvar j;
    generate
        for (j = 0; j < N; j = j + 1) begin : look
            assign not_zero[j] = memory_out[8*j +: 8] != 0;
        end
    endgenerate
    integer k;
    always @* begin
        one_lane = 0;
        for (k = N - 1; k >= 0; k = k - 1)
            if (to_do[k]) one_lane = k;
    end
    always @(posedge clk) begin
        got_a <= !reset && ((state == READ && name == ONE && !bad_command)
                            || (next_word && words_left != 1));
        got_b <= !reset && one_pick;
        one_step <= !reset && got_b;
        if (state == READ) begin
            waiting[0] <= 0;
            waiting[1] <= 0;
            slot <= 1'b1;
            fill_slot <= 1'b0;
            words_left <= value[23:$clog2(N)];
            b_place <= registers[2] - N * N;
        end else begin
            if (one_pick) waiting[slot][one_lane] <= 1'b0;
            if (next_word) begin
                slot <= !slot;
                words_left <= words_left - 22'd1;
                b_place <= b_place + N * N;
            end
            if (got_a) begin
                waiting[fill_slot] <= not_zero;
                fill_slot <= !fill_slot;
            end
        end
    end

    wire last_load = count == N - 1;
    wire last_bias = count == 3;
    wire last_save = count == N - 1 && (state == SAVING_8 || part == 3);
    assign clear = (state == SAVING || state == SAVING_8) && last_save;

    // SAVE8: round, divide by 2 "shift" times, then keep it between 0 and 127. To round, the
    // last bit that falls off is added again. After shifting that needs only a short addition.
    wire [32*N-1:0] row = totals[32*N*count[$clog2(N)-1:0] +: 32*N];
    wire [8*N-1:0] small_row;
    generate
        for (j = 0; j < N; j = j + 1) begin : shrink
            wire signed [31:0] total = row[32*j +: 32];
            wire [32:0] shrunk = {total, 1'b0} >> shift;        // only used if it is not negative
            wire [7:0]  rounded = {1'b0, shrunk[7:1]} + {7'd0, shrunk[0]};
            assign small_row[8*j +: 8] = total[31] ? 8'd0
                                         : shrunk[32:8] != 0 || rounded[7] ? 8'd127 : rounded;
        end
    endgenerate

    // Ask memory for something on this tick. The place for saving does not depend on the
    // command, so it is known early in the tick.
    reg         save_now;
    reg         was_bad;                       // the last tick asked for a bad address
    wire [31:0] save_address = state == SAVING ? address + part * N : address;
    assign memory_write = save_now && !was_bad && save_address < MEMORY_BYTES
                          && save_address[$clog2(N)-1:0] == 0;
    always @* begin
        memory_read = 1'b0;
        save_now = 1'b0;
        memory_address = address;
        memory_data = small_row;
        case (state)
            READ: begin
                memory_address = chosen;
                memory_read = name == LOADA || name == LOADB || name == BIAS || name == ONE;
            end
            LOADING_A, LOADING_B: memory_read = !last_load;
            LOADING_BIAS: memory_read = !last_bias;
            SAVING: begin
                save_now = 1'b1;
                memory_address = save_address;
                memory_data = row[8*N*part +: 8*N];
            end
            SAVING_8: save_now = 1'b1;
            DOING_ONE: begin
                memory_read = one_pick || (next_word && words_left != 1);
                if (one_pick) memory_address = b_place + one_lane * N;
            end
            default: ;
        endcase
    end
    wire bad_address = (memory_read || save_now)
                       && (memory_address >= MEMORY_BYTES
                           || memory_address[$clog2(N)-1:0] != 0);

    always @(posedge clk) begin
        if (reset) begin
            state <= IDLE;
            done <= 1'b0;
            error <= 1'b0;
            was_bad <= 1'b0;
            ticks <= 32'd0;
        end else begin
            if (running) ticks <= ticks + 32'd1;
            case (state)
                IDLE: if (start) begin
                    state <= READ;
                    done <= 1'b0;
                    error <= 1'b0;
                    ticks <= 32'd0;
                    line <= 16'd0;
                    shift <= 5'd0;
                    for (k = 0; k < 7; k = k + 1) begin registers[k] <= 32'sd0; again[k] <= 1'b0; end
                    registers[7] <= position;
                    again[7] <= $signed(position) > 1;
                end
                READ: begin
                    line <= next_line;
                    count <= 8'd0;
                    part <= 2'd0;
                    row_step <= name == BIAS ? N : value;
                    address <= name == SAVE || name == SAVE8 ? chosen
                             : name == BIAS || name == ONE ? chosen + N : chosen + value;
                    if (name == SET || name == ADD || name == LOOP) begin
                        registers[r] <= new_value;
                        again[r] <= !new_value[31] && new_value[30:1] != 0;    // more than 1
                    end
                    case (name)
                        STOP: begin state <= IDLE; done <= 1'b1; end
                        SWAP: begin
                            registers[0] <= chosen;
                            registers[r] <= registers[0];
                            again[0] <= again[r];
                            again[r] <= again[0];
                        end
                        SHIFT: shift <= value[4:0];
                        LOADA: state <= LOADING_A;
                        LOADB: state <= LOADING_B;
                        BIAS: state <= LOADING_BIAS;
                        MUL: state <= MULTIPLYING;
                        ONE: state <= DOING_ONE;
                        SAVE: state <= SAVING;
                        SAVE8: state <= SAVING_8;
                        default: ;
                    endcase
                end
                LOADING_A, LOADING_B, LOADING_BIAS: begin
                    count <= count + 8'd1;
                    address <= address + row_step;
                    if (state == LOADING_BIAS ? last_bias : last_load) state <= READ;
                end
                MULTIPLYING: begin
                    count <= count + 8'd1;
                    if (count == 3 * N - 3) state <= READ;
                end
                DOING_ONE: begin
                    if (next_word) address <= address + N;
                    if (to_do == 0 && words_left == 0) state <= READ;
                end
                SAVING, SAVING_8: begin
                    part <= part + 2'd1;
                    if (state == SAVING_8 || part == 3) begin
                        count <= count + 8'd1;
                        address <= address + row_step;
                    end
                    if (last_save) state <= READ;
                end
            endcase
            // A bad address is noted first, and stops us one tick later. Until then nothing is
            // saved.
            was_bad <= running && bad_address && !was_bad;
            if (was_bad || (state == READ && bad_command)) begin
                state <= IDLE;
                done <= 1'b1;
                error <= 1'b1;
            end
        end
    end
endmodule
