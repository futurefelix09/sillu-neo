// Gives quick_share (in pictures.v) a new division in every tick, and prints the answers.
module test_share;
    parameter integer COUNT = 1;
    reg clk = 0;
    always #5 clk = !clk;
    reg [35:0] questions [0:COUNT-1];      // top (20 bits), bottom (16 bits)
    reg [1023:0] file;
    reg [35:0] now = 0;
    wire [14:0] answer;
    quick_share share (.clk(clk), .on(6'h3f), .top(now[35:16]), .bottom(now[15:0]), .answer(answer));
    integer i;
    initial begin
        if (!$value$plusargs("questions=%s", file)) $finish;
        $readmemh(file, questions);
        for (i = 0; i < COUNT + 6; i = i + 1) begin
            now = questions[i < COUNT ? i : 0];
            @(posedge clk);
            #1 if (i >= 5 && i < COUNT + 5) $display("%0d", answer);
        end
        $finish;
    end
endmodule
