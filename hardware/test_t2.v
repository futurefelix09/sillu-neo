// Test bench (simulation only): sends camera pictures to Sillu Neo over the serial
// wire, prints what it says, and saves every picture it draws.
`timescale 1ns / 1ps
module test_t2;
    parameter PICTURES = 1, PIXELS = 400, FRAMES = 24, TICKS_PER_BIT = 32, SLOW = 1, PAINTERS = 8, KEPT = 1;
    parameter ROW = 16, MHZ = 40, WAIT = 4, EVERY = 156, REST = 12, RAM_WORDS = 1024;
    parameter [31:0] BASE = 0;

    reg clk = 0, reset = 1, to_chip = 1;
    wire from_chip, stuck;
    always #5 clk = ~clk;
    // A screen: it writes down every picture that is complete.
    reg screen_on = 0, listen_on = 0;
    wire [15:0] colour;
    wire next_line, next_picture, seen, speaker;
    reg [15:0] dots [0:1048575];
    integer dot = 0, screen_file, dot_at, rest, beats = 0, listened = 0;
    always @(negedge clk) if (!reset) beats = beats + 1;
    always @(negedge clk) if (screen_on && !reset && seen && beats % SLOW == 0) begin
        dots[dot] = colour;
        dot = dot + 1;
    end
    always @(posedge next_picture) if (screen_on && !reset) begin
        for (dot_at = 0; dot_at < dot; dot_at = dot_at + 1) $fdisplay(screen_file, "%h", dots[dot_at]);
        dot = 0;
    end

    always @(negedge clk) if (dut.system.new_note)
        $display("NOTE %0d %0d", dut.system.note_voice, dut.system.note);

    // A loudspeaker: how long the wire was 1 in each 1024 ticks.
    integer choice, choices;
    reg [127:0] choose;
    integer sound_file, sound_ticks = 0, loud = 0;
    always @(negedge clk) if (listen_on && !reset) begin
        listened = listened + 1;
        if (listened % SLOW == 1 || SLOW == 1) begin
        if (sound_ticks % 1024 == 0 && sound_ticks != 0) begin
            $fdisplay(sound_file, "%h", loud);
            loud = 0;
        end
        loud = loud + speaker;
        sound_ticks = sound_ticks + 1;
        end
    end

    // A flash chip that knows one command: read.
    wire flash_select, flash_clock, flash_out, flash_talk;
    reg [3:0] flash_in = 4'bx;
    reg [7:0] command;
    reg [7:0] kept [0:1048575];
    reg [31:0] question;
    integer flash_bits = 0;
    // It is slow: no step may be shorter than a beat, whatever our clock is.
    time flash_step = 0;
    always @(flash_select or flash_clock) begin
        if (!reset && flash_step != 0 && $time - flash_step < SLOW * 10) begin
            $display("PROBLEM flash too fast");
            $finish;
        end
        flash_step = $time;
    end
    always @(posedge flash_clock) if (!flash_select) begin
        if (flash_bits < 40) {command, question} = {command[6:0], question, flash_out};
        if (flash_talk !== (flash_bits < 40)) begin
            $display("PROBLEM flash wire");
            $finish;
        end
        flash_bits = flash_bits + 1;
        if (flash_bits == 40 && command != 8'h6C) begin
            $display("PROBLEM flash command");
            $finish;
        end
    end
    always @(negedge flash_clock or posedge flash_select)
        if (flash_select) begin
            flash_bits = 0;
            flash_in <= #6 4'bx;
        end else if (flash_bits >= 48)
            flash_in <= #6 flash_bits % 2 ? kept[question + (flash_bits - 48) / 2][3:0] : kept[question + (flash_bits - 48) / 2][7:4];

    // The RAM chip.
    wire ram_ask, ram_write, ram_mine, ram_half, ram_ready, ram_answer, ram_answer_mine;
    wire [30:2] ram_at;
    wire [31:0] ram_out;
    wire [511:0] ram_in;
    test_ram #(.ROW(ROW), .MHZ(MHZ), .WAIT(WAIT), .EVERY(EVERY), .REST(REST), .WORDS(RAM_WORDS), .BASE(BASE)) ram (
        .clk(clk), .reset(reset), .ask(ram_ask), .write(ram_write), .mine(ram_mine), .half(ram_half), .at(ram_at), .data(ram_out),
        .ready(ram_ready), .answer(ram_answer), .answer_mine(ram_answer_mine), .in(ram_in)
    );

    board dut (.clk(clk), .reset(reset), .serial_in(to_chip),
               .serial_out(from_chip), .stuck(stuck), .screen_on(screen_on),
               .screen_colour(colour), .screen_next_line(next_line), .screen_next_picture(next_picture),
               .screen_seen(seen), .speaker(speaker), .flash_select(flash_select),
               .flash_clock(flash_clock), .flash_out(flash_out), .flash_talk(flash_talk), .flash_in(flash_in),
               .ram_ask(ram_ask), .ram_write(ram_write), .ram_mine(ram_mine), .ram_half(ram_half), .ram_at(ram_at), .ram_out(ram_out),
               .ram_ready(ram_ready), .ram_answer(ram_answer), .ram_answer_mine(ram_answer_mine), .ram_in(ram_in));

    reg [7:0] pixels [0:PICTURES*PIXELS-1];
    reg [1023:0] name, folder;
    reg [7:0] answer;
    integer picture, pixel, i, left, ticks = 0, begin_tick, answer_ticks, drawn = 0, draw_begin = 0;
    always @(posedge clk) ticks = ticks + 1;

    // Look straight into the picture memory each time a drawing is finished.
    wire done = dut.system.drawing.done;
    genvar k, s;
    generate
        for (k = 0; k < PAINTERS; k = k + 1) begin : save
            reg [2047:0] file;
            for (s = 0; s < KEPT; s = s + 1) begin : on
                reg [2047:0] file;
                always @(posedge done) if (!reset && dut.system.side == s) begin
                    $sformat(file, "%0s/drawn_%0d_pixels_%0d.hex", folder, drawn, k);
                    $writememh(file, dut.system.drawing.room[s].lane[k].pixels);
                end
            end
            always @(posedge done) if (!reset) begin
                $sformat(file, "%0s/drawn_%0d_depths_%0d.hex", folder, drawn, k);
                $writememh(file, dut.system.drawing.bank[k].depths);
            end
        end
    endgenerate
    generate
        for (s = 0; s < KEPT; s = s + 1) begin : marks
            reg [2047:0] file;
            integer list, list_at;
            always @(posedge done) if (!reset && dut.system.side == s) begin
                $sformat(file, "%0s/drawn_%0d_fades.hex", folder, drawn);
                $writememh(file, dut.system.drawing.room[s].fades);
                $sformat(file, "%0s/drawn_%0d_stamps.hex", folder, drawn);
                list = $fopen(file, "w");   // and the number of this picture at the end
                for (list_at = 0; list_at < dut.system.drawing.GROUPS; list_at = list_at + 1)
                    $fdisplay(list, "%h", dut.system.drawing.room[s].stamps[list_at]);
                $fdisplay(list, "%h", dut.system.drawing.now);
                $fclose(list);
            end
        end
    endgenerate
    always @(negedge done) if (!reset) draw_begin = ticks;
    always @(posedge done) if (!reset) begin
        $display("DRAWN ticks=%0d", ticks - draw_begin);
        #1 drawn = drawn + 1;
    end

    task send(input [7:0] value);
        begin
            to_chip = 0;
            repeat (TICKS_PER_BIT) @(negedge clk);
            for (i = 0; i < 8; i = i + 1) begin
                to_chip = value[i];
                repeat (TICKS_PER_BIT) @(negedge clk);
            end
            to_chip = 1;
            repeat (TICKS_PER_BIT) @(negedge clk);
        end
    endtask

    task listen;
        begin
            begin_tick = ticks;
            while (from_chip !== 1'b0) begin
                @(negedge clk);
                if (stuck === 1'b1 || ticks - begin_tick > 5000000 * SLOW) begin
                    $display("PROBLEM stuck=%b", stuck);
                    $finish;
                end
            end
            answer_ticks = ticks - begin_tick;
            repeat (TICKS_PER_BIT / 2) @(negedge clk);
            for (i = 0; i < 8; i = i + 1) begin
                repeat (TICKS_PER_BIT) @(negedge clk);
                answer[i] = from_chip;
            end
            repeat (TICKS_PER_BIT) @(negedge clk);
            $display("ANSWER %c ticks=%0d", answer, answer_ticks);
            if (answer == "E") $finish;
        end
    endtask

    initial begin
        if (!$value$plusargs("folder=%s", folder)) $finish;
        if ($value$plusargs("pictures=%s", name)) $readmemh(name, pixels);
        if ($value$plusargs("flash=%s", name)) $readmemh(name, kept);
        if ($value$plusargs("ram=%s", name)) $readmemh(name, ram.words);
        if (!$value$plusargs("screen=%d", screen_on)) screen_on = 0;
        if (!$value$plusargs("listen=%d", listen_on)) listen_on = 0;
        if (!$value$plusargs("rest=%d", rest)) rest = 0;
        if (!$value$plusargs("choices=%d", choices)) choices = 0;
        if (!$value$plusargs("choose=%h", choose)) choose = 0;
        if (screen_on) begin $sformat(name, "%0s/screen.hex", folder); screen_file = $fopen(name, "w"); end
        if (listen_on) begin $sformat(name, "%0s/sound.hex", folder); sound_file = $fopen(name, "w"); end
        repeat (4) @(negedge clk);
        reset = 0;
        // The loader asks which program to load. Listen to its questions, and answer them.
        for (choice = 0; choice < choices; choice = choice + 1) begin
            answer = 0;
            while (answer != "?") listen;
            send(choose[8*choice +: 8]);
        end
        for (picture = 0; picture < PICTURES; picture = picture + 1) begin
            for (pixel = 0; pixel < PIXELS; pixel = pixel + 1) send(pixels[picture*PIXELS + pixel]);
            for (left = 0; left <= FRAMES; left = left + 1) listen;
        end
        while (!done) @(negedge clk);       // the last picture
        repeat (rest) @(negedge clk);
        $finish;
    end
endmodule
