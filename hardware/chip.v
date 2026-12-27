// The whole small chip: grid + command reader + program and data memory.
//
// While the chip is not running, a "host" (a computer, or later a small
// processor on the same chip) can fill the memories and read the answer.
module chip #(
    parameter N = 4,
    parameter MEMORY_BYTES = 1024,         // data, a multiple of N
    parameter PROGRAM_WORDS = 64,
    parameter PROGRAM_FILE = "",           // starting contents, if any
    parameter DATA_FILE = ""
) (
    input  wire           clk,
    input  wire           reset,
    input  wire           start,
    input  wire [31:0]    position,
    output wire           running,
    output wire           done,
    output wire           error,
    output wire [31:0]    ticks,

    input  wire           host_use_data,   // read or write the data memory
    input  wire           host_write_program,
    input  wire           host_write_data,
    input  wire [31:0]    host_address,    // counted in words, not bytes
    input  wire [8*N-1:0] host_data_in,
    output wire [8*N-1:0] host_data_out
);
    localparam DATA_WORDS = MEMORY_BYTES / N;

    wire [15:0]       program_address;
    wire [31:0]       command, memory_address;
    wire              memory_read, memory_write, program_read;
    wire              one_pick, one_slot, one_step;
    wire [$clog2(N)-1:0] one_lane;
    wire [8*N-1:0]    memory_in, memory_out;
    wire              load_a, load_b, load_bias, clear, step;
    wire [7:0]        count;
    wire [32*N*N-1:0] totals;
    assign host_data_out = memory_out;

    control #(.N(N), .MEMORY_BYTES(MEMORY_BYTES)) control_unit (
        .clk(clk), .reset(reset), .start(start), .position(position),
        .running(running), .done(done), .error(error), .ticks(ticks),
        .program_address(program_address), .program_read(program_read),
        .command(command),
        .memory_address(memory_address), .memory_read(memory_read),
        .memory_write(memory_write), .memory_data(memory_in),
        .memory_out(memory_out),
        .load_a(load_a), .load_b(load_b), .load_bias(load_bias),
        .clear(clear), .step(step), .count_out(count), .totals(totals),
        .one_pick(one_pick), .one_slot(one_slot), .one_lane(one_lane),
        .one_step(one_step)
    );

    grid #(.N(N)) calculators (
        .clk(clk), .reset(reset), .load_a(load_a), .load_b(load_b),
        .load_bias(load_bias), .load_place(count), .load_data(memory_out),
        .clear(clear), .step(step), .tick(count), .totals(totals),
        .one_pick(one_pick), .one_slot(one_slot), .one_lane(one_lane),
        .one_step(one_step)
    );

    wire program_write = !running && host_write_program;
    memory #(.WIDTH(32), .WORDS(PROGRAM_WORDS), .FILE(PROGRAM_FILE)) program_memory (
        .clk(clk), .enable(program_write || program_read), .write(program_write),
        .address(program_write ? host_address[$clog2(PROGRAM_WORDS)-1:0]
                               : program_address[$clog2(PROGRAM_WORDS)-1:0]),
        .data_in(host_data_in[31:0]), .data_out(command)
    );

    memory #(.WIDTH(8*N), .WORDS(DATA_WORDS), .FILE(DATA_FILE)) data_memory (
        .clk(clk),
        .enable(running ? memory_read || memory_write : host_use_data),
        // A bad address stops the chip, but must not damage the memory first.
        .write(running ? memory_write && memory_address < MEMORY_BYTES
                         && memory_address[$clog2(N)-1:0] == 0
                       : host_write_data),
        .address(running ? memory_address[$clog2(N) +: $clog2(DATA_WORDS)]
                         : host_address[$clog2(DATA_WORDS)-1:0]),
        .data_in(running ? memory_in : host_data_in), .data_out(memory_out)
    );
endmodule
