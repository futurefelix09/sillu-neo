// Makes sound with four voices and one wire. A program writes one number, the note, and the
// voice does the rest by itself:
//
//   bits 14:0   pitch: at 40 MHz, 1 means 0.6 vibrations per second
//   bits 19:15  slide, -16 to 15: the pitch goes up or down all the time
//   bits 21:20  shape: 0 square (like old games), 1 triangle (soft), 2 saw (sharp), 3 noise
//   bits 25:22  fade: 1 = gone in 0.1 seconds, 15 = in 1.5 seconds, 0 = never
//   bits 31:26  loudness, 0 to 63. With 0 the voice is quiet
//
// Every 1024 beats there is a new loudness for the loudspeaker (39,062 each second). The wire
// is 1 for a longer or shorter part of these beats. A small filter outside makes that smooth.
// The voices share one multiplier, because they take turns.
module sound (
    input  wire        clk, reset,
    input  wire        beat,               // 40 million times each second
    input  wire        write,
    input  wire [1:0]  voice,
    input  wire [31:0] note,
    output reg         speaker
);
    reg [9:0] count;
    reg [5:0] slow;                            // pitch and loudness change every 64th time
    // The first 16 ticks are for the voices, 4 for each. Then this counter stands still, so
    // everything that it feeds rests too.
    reg [4:0] turn;
    wire [1:0] step = turn[1:0], v = turn[3:2];
    wire work = !turn[4];

    reg [31:0] notes [0:3];                    // new notes wait here for their turn
    reg [3:0]  fresh, on;
    reg [52:0] voices [0:3];
    wire [3:0] this_one = 4'd1 << v;
    wire is_fresh = |(fresh & this_one), is_on = |(on & this_one);
    always @(posedge clk) if (write) notes[voice] <= note;

    // The voice whose turn it is.
    reg        alive, noise;
    reg [3:0]  faded, fade;
    reg [15:0] phase;
    reg [14:0] pitch;
    reg [4:0]  slide;
    reg [1:0]  shape;
    reg [5:0]  loud;
    reg [15:0] random;
    wire [16:0] phase_next = {1'b0, phase} + {2'b0, pitch};
    wire [15:0] pitch_next = {1'b0, pitch} + {{11{slide[4]}}, slide};
    wire fades = fade != 0 && faded + 4'd1 == fade;

    wire [5:0] high = shape == 0 ? {6{phase[15]}}
                    : shape == 1 ? phase[14:9] ^ {6{phase[15]}}
                    : shape == 2 ? phase[15:10] : {6{noise}};
    wire signed [5:0] wave = {!high[5], high[4:0]};    // from -32 to 31
    wire signed [6:0] strength = {1'b0, loud};
    reg signed [12:0] product;
    reg signed [14:0] total;
    reg [9:0] level;

    always @(posedge clk) begin
        fresh <= (fresh & ~(beat && work && step == 0 ? this_one : 4'd0)) | (write ? 4'd1 << voice : 4'd0);
        if (beat) begin
            if (work) case (step)
                0: if (is_fresh) begin
                    {loud, fade, shape, slide, pitch} <= notes[v];
                    {phase, faded, noise} <= 0;
                    alive <= notes[v][31:26] != 0;
                end else begin
                    {loud, fade, shape, slide, pitch, phase, faded, noise} <= voices[v];
                    alive <= is_on;
                end
                1: begin
                    phase <= phase_next[15:0];
                    if (phase_next[16]) begin
                        noise <= random[0];
                        random <= {random[0] ^ random[2] ^ random[3] ^ random[5], random[15:1]};
                    end
                    if (slow == 0) begin
                        pitch <= pitch_next[14:0];
                        faded <= fades ? 4'd0 : faded + 4'd1;
                        loud <= loud - {5'd0, fades};
                        // It ends when it is quiet, too low or too high.
                        if (pitch_next[15] || (fades && loud == 1)) alive <= 0;
                    end
                end
                2: product <= wave * strength;
                3: begin
                    if (alive) begin
                        voices[v] <= {loud, fade, shape, slide, pitch, phase, faded, noise};
                        total <= total + product;
                    end
                    on <= alive ? on | this_one : on & ~this_one;
                end
            endcase
            count <= count + 10'd1;
            if (work) turn <= turn + 5'd1;
            if (count == 1023) begin
                turn <= 0;
                level <= 10'd512 + total[13:4];
                total <= 0;
                slow <= slow + 6'd1;
            end
            speaker <= count < level;
        end
        if (reset) begin
            {count, turn, slow, fresh, on, total, speaker, alive} <= 0;
            level <= 512;
            random <= 16'hACE1;
        end
    end
endmodule
