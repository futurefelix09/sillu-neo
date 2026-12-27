// N x N calculators, and the two blocks of numbers they work on.
// A moves right and B moves down. Row i and column j start i and j ticks late,
// so the right pairs meet. One multiply takes 3N - 2 ticks.
//
// The ONE command works differently, and only uses row 0: every calculator in
// the row gets the same number from A, and its own number from one row of B.
module grid #(
    parameter N = 4                        // must be 4, 8, 16...
) (
    input  wire              clk,
    input  wire              reset,
    input  wire              load_a,       // store one row of block A
    input  wire              load_b,       // store one row of block B
    input  wire              load_bias,    // set some columns of totals
    input  wire [7:0]        load_place,   // which row, or which group of columns
    input  wire [8*N-1:0]    load_data,
    input  wire              clear,
    input  wire              step,
    input  wire [7:0]        tick,         // 0 to 3N - 3 during a multiply
    input  wire              one_pick,     // ONE: take this number from A
    input  wire              one_slot,     // which row of block A it is in
    input  wire [$clog2(N)-1:0] one_lane,  // and which place in that row
    input  wire              one_step,     // ONE: multiply it by row 0 of block B
    output wire [32*N*N-1:0] totals
);
    localparam GROUP = N / 4;              // 32-bit numbers in one memory word

    reg [8*N-1:0] a_block [0:N-1];
    reg [8*N-1:0] b_block [0:N-1];

    always @(posedge clk) begin
        if (load_a) a_block[load_place[$clog2(N)-1:0]] <= load_data;
        if (load_b) b_block[load_place[$clog2(N)-1:0]] <= load_data;
    end

    // The number waits here until its row of B arrives.
    reg [7:0] one_next, one_a;
    always @(posedge clk) begin
        if (one_pick) one_next <= a_block[one_slot][8*one_lane +: 8];
        if (load_b) one_a <= one_next;
    end

    // Wires between calculators. Column 0 and row 0 are the edges of the grid.
    wire [7:0] a      [0:N*(N+1)-1];
    wire [7:0] b      [0:N*(N+1)-1];
    wire       a_real [0:N*(N+1)-1];
    wire       b_real [0:N*(N+1)-1];

    genvar i, j;
    generate
        for (i = 0; i < N; i = i + 1) begin : edges
            wire [7:0] place = tick - i;   // which number enters now
            wire       real_now = tick >= i && place < N;
            wire [8*N-1:0] a_row = a_block[i];
            wire [8*N-1:0] b_row = b_block[place[$clog2(N)-1:0]];
            assign a[i*(N+1)]      = a_row[8*place[$clog2(N)-1:0] +: 8];
            assign b[i]            = one_step ? b_block[0][8*i +: 8] : b_row[8*i +: 8];
            assign a_real[i*(N+1)] = real_now;
            assign b_real[i]       = real_now || one_step;
        end
        for (i = 0; i < N; i = i + 1) begin : row
            for (j = 0; j < N; j = j + 1) begin : column
                wire one = i == 0 && one_step;
                calculator cell_ij (
                    .clk(clk), .reset(reset), .step(step || one), .pass(step), .clear(clear),
                    .set(load_bias && load_place == j / GROUP),
                    .set_value(load_data[32*(j % GROUP) +: 32]),
                    .a_in(one ? one_a : a[i*(N+1) + j]),         .b_in(b[i*N + j]),
                    .a_real_in(one || a_real[i*(N+1) + j]), .b_real_in(b_real[i*N + j]),
                    .a_out(a[i*(N+1) + j + 1]),      .b_out(b[(i+1)*N + j]),
                    .a_real_out(a_real[i*(N+1) + j + 1]),
                    .b_real_out(b_real[(i+1)*N + j]),
                    .total(totals[32*(i*N + j) +: 32])
                );
            end
        end
    endgenerate
endmodule
