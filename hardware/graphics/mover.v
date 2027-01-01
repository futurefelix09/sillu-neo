// The mover: turns and places corners, lights them, and finds their spots on the
// screen. It works like a factory line: a new corner can start every 10 ticks,
// and each is finished 19 ticks after it started.
module mover #(
    parameter integer WIDTH = 160, HEIGHT = 120,
    parameter integer LIGHT_X = 0, LIGHT_Y = 0, LIGHT_Z = 16384,
    parameter integer NEAR = 2048, AMBIENT = 60
) (
    input  wire         clk, reset, start,  // start only when ready
    input  wire [95:0]  corner,             // direction z, y, x, then place z, y, x
    input  wire [143:0] turn,               // the 3x3 grid, first number at the bottom
    input  wire [59:0]  place,              // away, up, right
    output wire         ready,
    output wire         done,               // the result is ready, in this tick only
    output wire [56:0]  result              // can be drawn, light, depth, y, x
);
    localparam SCALE = HEIGHT * 5 / 4 * 16;

    reg [95:0] c;
    reg [18:0] at;                          // at[s]: a corner started s ticks ago
    assign ready = !(|at[8:0]);
    assign done = at[18];
    always @(posedge clk) if (reset || start || at != 0) begin
        at <= reset ? 19'd0 : {at[17:0], start};
        if (start) c <= corner;
    end

    // Three multipliers and their sum. Each job takes three ticks:
    //   0-2 turn the direction, 3-5 turn the place, 6 light, 9 brightness
    reg  signed [17:0] a0, a1, a2, b0, b1, b2;
    reg  signed [35:0] p0, p1, p2;
    reg  signed [17:0] nx, ny, nz;          // which way the surface faces
    reg  [14:0] facing;
    wire [47:0] numbers = at[0] || at[1] || at[2] ? c[95:48] : c[47:0];
    wire [47:0] row = at[0] || at[3] ? turn[47:0] : at[1] || at[4] ? turn[95:48] : turn[143:96];
    always @(posedge clk) if (|at[10:0]) begin     // otherwise it rests
        if (at[6]) begin
            {a0, a1, a2} <= {nx, ny, nz};
            b0 <= LIGHT_X;
            b1 <= LIGHT_Y;
            b2 <= LIGHT_Z;
        end else if (at[9]) begin
            {a0, a1, a2} <= {3'b0, facing, 36'b0};
            b0 <= 255 - AMBIENT;
        end else begin
            a0 <= $signed(numbers[15:0]);
            a1 <= $signed(numbers[31:16]);
            a2 <= $signed(numbers[47:32]);
            b0 <= $signed(row[15:0]);
            b1 <= $signed(row[31:16]);
            b2 <= $signed(row[47:32]);
        end
        p0 <= a0 * b0;
        p1 <= a1 * b1;
        p2 <= a2 * b2;
    end
    wire signed [35:0] total = p0 + p1 + p2;
    wire signed [21:0] turned = total >>> 14;

    reg  signed [19:0] x, y, z;             // where the camera sees the corner
    reg  signed [35:0] far_x, far_y;
    reg  [7:0]  bright;
    reg         close;
    always @(posedge clk) begin
        if (at[2]) nx <= turned[17:0];
        if (at[3]) ny <= turned[17:0];
        if (at[4]) nz <= turned[17:0];
        if (at[5]) x <= turned + $signed(place[19:0]);
        if (at[6]) y <= turned + $signed(place[39:20]);
        if (at[7]) z <= $signed(place[59:40]) - turned;
        if (at[8]) begin
            facing <= turned < 0 ? 15'd0 : turned > 16384 ? 15'd16384 : turned[14:0];
            close <= z < NEAR;
        end
        if (at[11]) bright <= AMBIENT + turned;
        if (at[7] || at[6]) begin
            far_x <= x * $signed(SCALE);
            far_y <= y * $signed(SCALE);
        end
    end

    // Divide by the distance. Answers too big for the divider are far off the screen.
    wire signed [18:0] shift_x, shift_y, depth;
    divide div_x (.clk(clk), .reset(reset), .start(at[8]), .top(far_x), .bottom(z),
                  .busy(), .answer(shift_x));
    divide div_y (.clk(clk), .reset(reset), .start(at[8]), .top(far_y), .bottom(z),
                  .busy(), .answer(shift_y));
    divide div_z (.clk(clk), .reset(reset), .start(at[8]), .top(36'd65535 * NEAR), .bottom(z),
                  .busy(), .answer(depth));
    wire signed [19:0] screen_x = shift_x + WIDTH * 8;
    wire signed [19:0] screen_y = HEIGHT * 8 - shift_y;
    wire fits = screen_x >= -32768 && screen_x <= 32767 && screen_y >= -32768 && screen_y <= 32767;
    assign result = {fits && !close, bright, depth[15:0],
                     screen_y[15:0], screen_x[15:0]};
endmodule
