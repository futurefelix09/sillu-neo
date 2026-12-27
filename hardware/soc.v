// Sillu-T1, the system on a chip: a small processor, the AI engine, memory and a serial
// port. A picture comes in on serial_in, and the answer goes out on serial_out.
//
// The processor sees everything as addresses:
//   0x00000000  its own memory (its program)
//   0x20000000  the AI engine's data memory
//   0x30000000  AI engine: write = start, read = {error, done}
//   0x40000000  serial port: write = send a byte, read = the next byte
//   0x40000004  serial port: read = 1 if a byte was lost
//
// If the answer is not there yet (no byte, or the AI engine is still working),
// the processor simply rests until it is. That saves power.
module soc #(
    parameter N = 4,
    parameter MEMORY_BYTES = 1024,
    parameter TICKS_PER_BIT = 32,
    parameter OUR_PROCESSOR = 1,           // 0 = PicoRV32
    parameter FIRMWARE_FILE = "",          // the processor's program
    parameter PROGRAM_FILE = "",           // the AI engine's commands
    parameter DATA_FILE = ""               // the AI model's weights
) (
    input  wire clk,
    input  wire reset,
    input  wire serial_in,
    output wire serial_out,
    output wire stuck                      // the processor met a bad instruction
);
    wire        valid, fetching;
    wire [31:0] address, data_address, data_in;
    wire [3:0]  write_bytes;
    reg  [31:0] data_out;
    reg         ready;

    generate
        if (OUR_PROCESSOR) begin : ours
            processor manager (
                .clk(clk), .reset(reset), .stuck(stuck), .valid(valid), .ready(ready),
                .address(address), .data_out(data_in), .write_bytes(write_bytes),
                .data_in(data_out), .fetching(fetching), .data_address(data_address)
            );
        end else begin : pico              // only to compare with ours
            assign data_address = address;
            picorv32 #(
                .ENABLE_COUNTERS(0), .ENABLE_COUNTERS64(0)
            ) manager (
                .clk(clk), .resetn(!reset), .trap(stuck),
                .mem_valid(valid), .mem_instr(fetching), .mem_ready(ready), .mem_addr(address),
                .mem_wdata(data_in), .mem_wstrb(write_bytes), .mem_rdata(data_out),
                .mem_la_read(), .mem_la_write(), .mem_la_addr(), .mem_la_wdata(),
                .mem_la_wstrb(), .pcpi_valid(), .pcpi_insn(), .pcpi_rs1(), .pcpi_rs2(),
                .pcpi_wr(1'b0), .pcpi_rd(32'd0), .pcpi_wait(1'b0), .pcpi_ready(1'b0),
                .irq(32'd0), .eoi(), .trace_valid(), .trace_data()
            );
        end
    endgenerate

    wire done, error, busy, byte_ready, lost;
    // Instructions always come from the processor's own memory.
    wire [3:0] place = fetching ? 4'd0 : data_address[31:28];
    wire serial_data = place == 4 && !data_address[2];
    wire reading = write_bytes == 4'b0000;
    wire not_yet = (serial_data && (reading ? !byte_ready : busy))
                   || (place == 3 && reading && !done);

    // Every request takes two ticks: do it on the first, answer on the second.
    // The first tick waits until there is something to do.
    wire first = valid && !ready && !not_yet;
    wire write = first && write_bytes == 4'b1111;    // whole 32-bit words only
    always @(posedge clk) ready <= !reset && first;

    reg start;                             // one tick later, to allow a faster clock
    always @(posedge clk) start <= !reset && write && place == 3;

    wire [31:0] own_data;
    memory #(.WIDTH(32), .WORDS(256), .FILE(FIRMWARE_FILE)) own_memory (
        .clk(clk), .enable(first && place == 0), .write(write && place == 0), .address(address[9:2]),
        .data_in(data_in), .data_out(own_data)
    );

    wire [8*N-1:0] engine_data;
    chip #(.N(N), .MEMORY_BYTES(MEMORY_BYTES), .PROGRAM_WORDS(64),
           .PROGRAM_FILE(PROGRAM_FILE), .DATA_FILE(DATA_FILE)) engine (
        .clk(clk), .reset(reset), .start(start), .position(32'd0),
        .running(), .done(done), .error(error), .ticks(),
        .host_use_data(first && place == 2), .host_write_program(1'b0), .host_write_data(write && place == 2),
        .host_address({6'd0, data_address[27:2]}), .host_data_in(data_in),
        .host_data_out(engine_data)
    );

    wire [7:0] received;
    serial #(.TICKS_PER_BIT(TICKS_PER_BIT)) port (
        .clk(clk), .reset(reset), .wire_in(serial_in), .wire_out(serial_out),
        .send(write && serial_data), .send_byte(data_in[7:0]), .busy(busy),
        .take(first && reading && serial_data), .received(received),
        .ready(byte_ready), .lost(lost)
    );

    reg [31:0] other_data;
    always @(posedge clk)
        if (first && place >= 3)
            other_data <= place == 3 ? {30'd0, error, done}
                        : data_address[2] ? {31'd0, lost} : {24'd0, received};

    always @*
        case (place)
            4'd0: data_out = own_data;
            4'd2: data_out = engine_data;
            default: data_out = other_data;
        endcase
endmodule
