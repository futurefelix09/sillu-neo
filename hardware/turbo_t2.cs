// Runs Sillu Neo in the fast simulator (hardware/turbo.py), with real circuits, tick by tick.
//
//   talk: sends bytes and listens, like test_t2.v, and saves every picture it draws
//   tell: sends bytes, and writes down what the chip says until it is finished (stories)
//   speed: plays without a window for some pictures, and measures how fast the simulator is
//   play: shows the picture in a window, plays the sound and sends the keys, 30 times each
//         second. With a file for the flash chip, the loader first asks which game to load
//
// Arguments: folder with the memory contents, width, height, painters, ticks per bit, job...
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Drawing.Imaging;
using System.Globalization;
using System.IO;
using System.Runtime.InteropServices;
using System.Threading;
using System.Windows.Forms;

// A RAM chip, LPDDR4 with its two lanes. chip/ram.py explains the numbers. Only the parts that are
// used take room in the computer. ram.txt has its size and times, and ram.bin what is in it.
class Ram
{
    class Answer { public long When; public ulong Mine; public ulong[] Row; }
    readonly Chip chip;
    readonly uint[][] parts;               // 1 MB each
    const int Speed = 6400;
    readonly int row, cost, wait, every, rest, most;
    readonly Queue<Answer> coming = new Queue<Answer>();
    readonly Action<ulong>[] give;
    long now;
    readonly int[] may = new int[2];       // for each lane. Rows take turns
    bool answered;

    public Ram(Chip chip, string folder)
    {
        this.chip = chip;
        string[] n = File.ReadAllText(folder + "/ram.txt").Split(' ');
        parts = new uint[int.Parse(n[0])][];
        row = int.Parse(n[1]); cost = row * int.Parse(n[2]); wait = int.Parse(n[3]);
        every = int.Parse(n[4]); rest = int.Parse(n[5]);
        most = 2 * cost + Speed;
        give = new Action<ulong>[] { chip.Set_ram_in_0, chip.Set_ram_in_1, chip.Set_ram_in_2, chip.Set_ram_in_3,
                                     chip.Set_ram_in_4, chip.Set_ram_in_5, chip.Set_ram_in_6, chip.Set_ram_in_7 };
        byte[] first = File.ReadAllBytes(folder + "/ram.bin");
        long at = long.Parse(n[6]) / 4;
        for (int i = 0; i + 3 < first.Length; i += 4) Write(at + i / 4, BitConverter.ToUInt32(first, i));
    }

    void Write(long word, uint value)
    {
        if (word >> 18 >= parts.Length) throw new Exception("PROBLEM ram address " + 4 * word);
        if (parts[word >> 18] == null) parts[word >> 18] = new uint[1 << 18];
        parts[word >> 18][word & 0x3FFFF] = value;
    }

    // The chip starts again. The RAM keeps what is in it, but forgets the questions.
    public void Restart()
    {
        coming.Clear();
        now = 0;
        may[0] = may[1] = most;
        chip.Set_ram_answer(0);
        answered = false;
        After(1);
    }

    // Is there anything to do before the chip asks again?
    public bool Busy { get { return answered || coming.Count > 0 || chip.Get_ram_ask() != 0; } }

    // So many ticks are over. Now show the chip what it finds on the wires in the next one.
    public void After(int ticks)
    {
        now += ticks;
        for (int i = 0; i < 2; i++) may[i] = (int)Math.Min(may[i] + (ticks - 1L) * Speed, most);     // nobody asked, except perhaps now
        bool ready = now % every >= rest && may[0] >= cost && may[1] >= cost;
        chip.Set_ram_ready(ready ? 1UL : 0);
        bool answers = coming.Count > 0 && coming.Peek().When == now;
        if (answers || answered) chip.Set_ram_answer(answers ? 1UL : 0);
        answered = answers;
        if (answers)
        {
            Answer a = coming.Dequeue();
            chip.Set_ram_answer_mine(a.Mine);
            for (int i = 0; i < a.Row.Length; i++) give[i](a.Row[i]);
        }
        if (ready && chip.Get_ram_ask() != 0)
        {
            long word = (long)chip.Get_ram_at();
            bool half = chip.Get_ram_half() != 0;      // then the other half is not sent
            long upper = word / (row / 8) % 2, lane = word / (row / 4) % 2;
            if (chip.Get_ram_write() != 0) Write(word, (uint)chip.Get_ram_out());
            else
            {
                Answer a = new Answer { When = now + wait, Mine = chip.Get_ram_mine(), Row = new ulong[row / 8] };
                word &= -(row / 4);
                if (word >> 18 >= parts.Length) throw new Exception("PROBLEM ram address " + 4 * word);
                uint[] part = parts[word >> 18];
                int at = (int)(word & 0x3FFFF);
                if (part != null) for (int i = 0; i < a.Row.Length; i++) if (!half || i / (row / 16) == upper) a.Row[i] = part[at + 2 * i] | (ulong)part[at + 2 * i + 1] << 32;
                coming.Enqueue(a);
            }
            may[lane] -= half ? cost / 2 : cost;
        }
        for (int i = 0; i < 2; i++) may[i] = Math.Min(may[i] + Speed, most);
    }
}

unsafe class Board
{
    public readonly Chip Chip = new Chip();
    public readonly int Width, Height;
    public long Drawn, DrawTicks;          // pictures drawn so far, and ticks for the last one
    public Action<Board> Finished;         // called after each picture
    readonly int painters, bit;
    // The numbers of the chip's picture memories. For each side: there can be two pictures.
    readonly int[][] banks = new int[2][];
    readonly int[] depths, stamps = new int[2], fades = new int[2];
    long drawBegin;
    byte[] flash;                          // the flash chip outside
    int flashBits;
    ulong question;
    public Ram Ram;                        // the big RAM outside, or null
    bool flashClock;
    BinaryWriter screen, sound;            // what a screen and a loudspeaker would get
    List<ushort> dots = new List<ushort>();
    bool nextPicture;
    int screenDots, loud;
    long soundTicks, screenTicks, beats;
    readonly int slow;                     // ticks in a beat of the screen and the loudspeaker
    public Action<int, uint> Note;         // called for every new note: voice, note
    bool resting = true;

    public Board(string[] a)
    {
        string folder = a[0];
        Width = int.Parse(a[1]);
        Height = int.Parse(a[2]);
        painters = int.Parse(a[3]);
        bit = int.Parse(a[4].Split('/')[0]);
        slow = int.Parse(a[4].Split('/')[1]);
        Load("own_memory.words", folder + "/firmware.hex");
        Load("engine.program_memory.words", folder + "/program.hex");
        for (int i = 0; Chip.Memories.ContainsKey("engine.column[" + i + "].weights.words"); i++)
        {
            Load("engine.column[" + i + "].weights.words", folder + "/weights_" + i.ToString("x") + ".hex");
            for (int t = 1; Chip.Memories.ContainsKey("engine.column[" + i + "].notebook[" + t + "].words.words"); t++)
                Load("engine.column[" + i + "].notebook[" + t + "].words.words", folder + "/weights_" + i.ToString("x") + "_" + t + ".hex");
        }
        Load("drawing.memory", folder + "/graphics.hex");
        foreach (string name in Chip.Memories.Keys)
            if (name.EndsWith(".dots")) Load(name, folder + "/dots.hex");
            else if (name.EndsWith(".colours")) Load(name, folder + "/colours.hex");
        depths = new int[painters];
        for (int k = 0; k < painters; k++) depths[k] = Chip.Memories["drawing.bank[" + k + "].depths"];
        for (int s = 0; s < 2 && Chip.Memories.ContainsKey("drawing.room[" + s + "].stamps"); s++)
        {
            string room = "drawing.room[" + s + "].";
            banks[s] = new int[painters];
            for (int k = 0; k < painters; k++) banks[s][k] = Chip.Memories[room + "lane[" + k + "].pixels"];
            stamps[s] = Chip.Memories[room + "stamps"];
            fades[s] = Chip.Memories[room + "fades"];
        }
        if (File.Exists(folder + "/ram.txt")) Ram = new Ram(Chip, folder);
        Chip.Wake();
        Chip.Set_serial_in(1);
        Reset();
    }

    public void Reset()
    {
        Chip.Set_reset(1);
        for (int i = 0; i < 4; i++) Chip.Tick();
        Chip.Set_reset(0);
        if (Ram != null) Ram.Restart();
    }

    public void Connect(byte[] flash) { this.flash = flash; }
    public void Connect(BinaryWriter screen, int size) { this.screen = screen; screenDots = size; Chip.Set_screen_on(1); }
    public void Connect(BinaryWriter sound) { this.sound = sound; }

    // The flash chip knows one command: read. It listens when its clock goes up, and gives the
    // next bit when it goes down.
    void FlashTick()
    {
        if (Chip.Get_flash_select() != 0) { flashBits = 0; flashClock = false; return; }
        bool clock = Chip.Get_flash_clock() != 0;
        if (clock == flashClock) return;
        flashClock = clock;
        if (clock)
        {
            if (Chip.Get_flash_talk() != 0 != flashBits < 40) throw new Exception("PROBLEM flash wire");
            if (flashBits < 40) question = question << 1 | Chip.Get_flash_out();
            flashBits++;
        }
        else if (flashBits >= 48)
        {
            if ((question >> 32 & 255) != 0x6C) throw new Exception("PROBLEM flash command");
            long at = (long)(question & 0xFFFFFFFF) + (flashBits - 48) / 2;
            Chip.Set_flash_in(at < flash.Length ? (ulong)(flash[at] >> 4 - (flashBits & 1) * 4 & 15) : 15);
        }
    }

    // A screen writes down every picture that is complete.
    void ScreenTick()
    {
        if (screenTicks++ % slow != 0) return;
        if (Chip.Get_screen_seen() != 0) dots.Add((ushort)Chip.Get_screen_colour());
        bool next = Chip.Get_screen_next_picture() != 0;
        if (next && !nextPicture)
        {
            if (dots.Count != screenDots) throw new Exception("PROBLEM screen with " + dots.Count + " dots");
            foreach (ushort d in dots) screen.Write(d);
            dots.Clear();
        }
        nextPicture = next;
    }

    void SoundTick()
    {
        if (beats++ % slow != 0) return;
        if (soundTicks % 1024 == 0 && soundTicks != 0) { sound.Write((ushort)loud); loud = 0; }
        loud += (int)Chip.Get_speaker();
        soundTicks++;
    }

    void Load(string memory, string file)
    {
        int m = Chip.Memories[memory], size = Chip.Sizes[m], i = 0;
        foreach (string line in File.ReadAllLines(file))
        {
            if (i == size) throw new Exception(file + " does not fit");
            Chip.Poke(m, i++, ulong.Parse(line, NumberStyles.HexNumber));
        }
    }

    // Go on for up to "most" ticks, but stop when there is something to see. Returns how many.
    int Go(int most)
    {
        int made = 1;
        if (most < 2 || flash != null || screen != null || sound != null || Chip.Get_new_note() != 0 || (Ram != null && Ram.Busy)) Chip.Tick();
        else made = Chip.Go(most);
        if (Ram != null) Ram.After(made);
        if (flash != null) FlashTick();
        if (screen != null) ScreenTick();
        if (sound != null) SoundTick();
        if (Note != null && Chip.Get_new_note() != 0) Note((int)Chip.Get_note_voice(), (uint)Chip.Get_note());
        bool done = Chip.Get_drawing_done() != 0;
        if (done == resting) return made;
        resting = done;
        if (!done) { drawBegin = Chip.Ticks; return made; }
        DrawTicks = Chip.Ticks - drawBegin;
        Drawn++;
        if (Finished != null) Finished(this);
        return made;
    }

    // Go on until nothing is being drawn. False if that takes far too long.
    public bool FinishDrawing()
    {
        for (int i = 0; i < 5000000 * slow; i += Go(5000000 * slow - i))
            if (Chip.Get_drawing_done() != 0) return true;
        return false;
    }

    public void Wait(int ticks) { while (ticks > 0) ticks -= Go(ticks); }

    public void Send(int value)
    {
        int bits = value << 1 | 512;       // a 0, eight bits, a 1
        for (int i = 0; i < 10; i++)
        {
            Chip.Set_serial_in((ulong)(bits >> i & 1));
            Wait(bit);
        }
    }

    // Returns the next byte from the chip. waited: ticks until it began.
    public int Listen(out long waited)
    {
        long begin = Chip.Ticks;
        while (Chip.Get_serial_out() != 0)
        {
            Go(5000000 * slow + 1 - (int)(Chip.Ticks - begin));
            if (Chip.Get_stuck() != 0 || Chip.Ticks - begin > 5000000L * slow) { waited = -1; return -1; }
        }
        waited = Chip.Ticks - begin;
        Wait(bit / 2);
        int value = 0;
        for (int i = 0; i < 8; i++)
        {
            Wait(bit);
            value |= (int)Chip.Get_serial_out() << i;
        }
        Wait(bit);
        return value;
    }

    // Look straight into the picture memory, as a screen on the chip would. What was not
    // painted in this picture is background.
    public void Picture(int[] pixels) { Picture(pixels, (int)Chip.Get_drawing_side(), Chip.Get_drawing_now()); }

    // Another thread can do that while the chip draws the next picture on the other side. Then
    // the colours are right, but not the depths, because there is only one memory for them.
    public bool TwoSides { get { return banks[1] != null; } }
    public void Picture(int[] pixels, int side, ulong now)
    {
        int[] banks = this.banks[side];
        bool fresh = false;
        uint fade = 0;
        for (int i = 0; i < pixels.Length; i++)
        {
            int k = i % painters, at = i / painters;
            if (i % Width == 0) fade = (uint)Chip.Peek(fades[side], i / Width);
            if (k == 0) fresh = Chip.Peek(stamps[side], at) == now;
            pixels[i] = (int)(fresh ? (uint)(Chip.Peek(depths[k], at) << 16 | Chip.Peek(banks[k], at)) : fade);
        }
    }
}

// Plays the notes on the computer's loudspeaker. The simulated chip is much slower than a real
// one, so its own sound would be too slow. This calculates the same numbers as sound.v
// (hardware/sound.py has them too), but in real time.
class Speaker
{
    class Voice { public int Loud, Fade, Shape, Slide, Pitch, Phase, Faded, Noise; }
    const double Rate = 40e6 / 1024;
    Voice[] voices = new Voice[4];
    int random = 0xACE1, slow;
    readonly Stopwatch watch = Stopwatch.StartNew();
    double played;                         // samples since the start
    System.Media.SoundPlayer player;
    bool changed;

    public void Note(int voice, uint n)
    {
        if (!changed)                      // go on to the present moment first
        {
            double now = watch.Elapsed.TotalSeconds * Rate;
            for (; played < now && played > now - 80000; played++) Next(voices);
            played = now;
            changed = true;
        }
        if (n >> 26 == 0) { voices[voice] = null; return; }
        Voice v = voices[voice] = new Voice();
        v.Loud = (int)(n >> 26);
        v.Fade = (int)(n >> 22 & 15);
        v.Shape = (int)(n >> 20 & 3);
        v.Slide = (int)((n >> 15 & 31) ^ 16) - 16;
        v.Pitch = (int)(n & 0x7FFF);
    }

    int Next(Voice[] voices)
    {
        int total = 0;
        for (int i = 0; i < 4; i++)
        {
            Voice v = voices[i];
            if (v == null) continue;
            v.Phase += v.Pitch;
            if (v.Phase >> 16 != 0)
            {
                v.Phase &= 0xFFFF;
                v.Noise = random & 1;
                random = ((random ^ random >> 2 ^ random >> 3 ^ random >> 5) & 1) << 15 | random >> 1;
            }
            if (slow == 0)
            {
                v.Pitch += v.Slide;
                bool fades = v.Fade != 0 && (v.Faded + 1 & 15) == v.Fade;
                v.Faded = fades ? 0 : v.Faded + 1 & 15;
                if (fades) v.Loud--;
                if (v.Pitch < 0 || v.Pitch > 0x7FFF || (fades && v.Loud == 0)) { voices[i] = null; continue; }
            }
            int all = v.Phase >> 15 != 0 ? 63 : 0;
            int high = v.Shape == 0 ? all : v.Shape == 1 ? (v.Phase >> 9 & 63) ^ all
                     : v.Shape == 2 ? v.Phase >> 10 : v.Noise * 63;
            total += (high - 32) * v.Loud;
        }
        slow = slow + 1 & 63;
        return total >> 4;
    }

    // After each picture: if there was a new note, play everything that can be heard now.
    public void Play()
    {
        if (!changed) return;
        changed = false;
        Voice[] now = voices;
        int nowRandom = random, nowSlow = slow;
        voices = new Voice[4];
        for (int i = 0; i < 4; i++)
            if (now[i] != null)
                voices[i] = new Voice { Loud = now[i].Loud, Fade = now[i].Fade, Shape = now[i].Shape, Slide = now[i].Slide,
                                        Pitch = now[i].Pitch, Phase = now[i].Phase, Faded = now[i].Faded, Noise = now[i].Noise };
        const int Count = 65000;           // 1.7 seconds
        MemoryStream file = new MemoryStream();
        BinaryWriter w = new BinaryWriter(file);
        w.Write(new[] { 'R', 'I', 'F', 'F' }); w.Write(36 + 2 * Count);
        w.Write(new[] { 'W', 'A', 'V', 'E', 'f', 'm', 't', ' ' });
        w.Write(16); w.Write((short)1); w.Write((short)1);
        w.Write((int)Rate); w.Write(2 * (int)Rate); w.Write((short)2); w.Write((short)16);
        w.Write(new[] { 'd', 'a', 't', 'a' }); w.Write(2 * Count);
        for (int i = 0; i < Count; i++) w.Write((short)(Next(voices) * 40));
        voices = now;
        random = nowRandom;
        slow = nowSlow;
        file.Position = 0;
        System.Media.SoundPlayer old = player;
        player = new System.Media.SoundPlayer(file);
        try { player.Play(); } catch (Exception) { }    // no loudspeaker: play without sound
        if (old != null) old.Dispose();
    }
}

class Screen : Form
{
    const int Up = 4, Go = 16, Ai = 32;
    readonly Board board;
    readonly Bitmap bitmap;
    readonly int[] pixels;
    readonly string title;
    readonly double clock;
    readonly string[] menu;                // for the console: a key's number and a game's name
    readonly Speaker speaker = new Speaker();
    volatile bool choosing, again;
    volatile int keys, pressed;
    volatile bool closing;
    readonly Thread thread;
    System.Threading.Tasks.Task showing;

    public Screen(Board board, string title, double clock, string[] menu)
    {
        this.menu = menu;
        choosing = menu.Length > 0;
        this.board = board;
        this.title = title;
        this.clock = clock;
        pixels = new int[board.Width * board.Height];
        bitmap = new Bitmap(board.Width, board.Height, PixelFormat.Format16bppRgb565);
        ClientSize = new Size(960, 960 * board.Height / board.Width);
        BackColor = Color.Black;
        DoubleBuffered = true;
        KeyPreview = true;
        Text = title;
        StartPosition = FormStartPosition.CenterScreen;
        thread = new Thread(Run);
        thread.IsBackground = true;
        Shown += delegate { thread.Start(); };
        FormClosing += delegate { closing = true; };
    }

    static int Bit(Keys key)
    {
        switch (key)
        {
            case Keys.Left: case Keys.A: return 1;
            case Keys.Right: case Keys.D: return 2;
            case Keys.Up: case Keys.W: return Up;
            case Keys.Down: case Keys.S: return 8;
            case Keys.Space: case Keys.Enter: return Go;
            case Keys.P: return Ai;
        }
        return 0;
    }

    protected override bool ProcessCmdKey(ref Message m, Keys key)
    {
        if (key == Keys.Escape) { Close(); return true; }
        if (key == Keys.Back && menu.Length > 0) { again = true; return true; }
        return Bit(key) == 0 && base.ProcessCmdKey(ref m, key);
    }
    protected override bool IsInputKey(Keys key) { return true; }
    protected override void OnKeyDown(KeyEventArgs e) { keys |= Bit(e.KeyCode); pressed |= Bit(e.KeyCode); }
    protected override void OnKeyUp(KeyEventArgs e) { keys &= ~Bit(e.KeyCode); }
    protected override void OnDeactivate(EventArgs e) { keys = 0; }

    // The chip finished a picture. If it has room for two, it can go on while another processor
    // core gets this one. The next one waits until this is done, so they never mix.
    void Show(Board board)
    {
        int side = (int)board.Chip.Get_drawing_side();
        ulong now = board.Chip.Get_drawing_now();
        if (showing != null) showing.Wait();
        showing = null;
        if (board.TwoSides) showing = System.Threading.Tasks.Task.Run(() => Show(side, now));
        else Show(side, now);
    }

    void Show(int side, ulong now)
    {
        board.Picture(pixels, side, now);
        lock (bitmap)
        {
            BitmapData d = bitmap.LockBits(new Rectangle(0, 0, board.Width, board.Height),
                                           ImageLockMode.WriteOnly, PixelFormat.Format16bppRgb565);
            short[] row = new short[board.Width];
            for (int y = 0; y < board.Height; y++)
            {
                for (int x = 0; x < board.Width; x++) row[x] = (short)pixels[y * board.Width + x];
                Marshal.Copy(row, 0, (IntPtr)(d.Scan0.ToInt64() + y * d.Stride), board.Width);
            }
            bitmap.UnlockBits(d);
        }
        try { BeginInvoke((Action)Invalidate); } catch (InvalidOperationException) { }  // closed
    }

    // The console's loader asks which game to load, until a key chooses one.
    void Choose()
    {
        again = false;
        choosing = true;
        BeginInvoke((Action)Invalidate);
        board.Reset();
        long waited;
        while (board.Listen(out waited) != '?') if (waited < 0) throw new Exception("the chip stopped");
        pressed = keys = 0;
        while (!closing)
        {
            for (int i = 0; i < menu.Length; i += 2)
                if (pressed == int.Parse(menu[i]))
                {
                    board.Send(pressed);
                    pressed = 0;
                    choosing = false;
                    return;
                }
            Thread.Sleep(10);
        }
    }

    void Run()
    {
        board.Finished = Show;
        board.Note = speaker.Note;
        Stopwatch watch = Stopwatch.StartNew();
        double next = 0, shown = 0;
        long ticks = board.Chip.Ticks;
        int frames = 0;
        try
        {
            if (menu.Length > 0) Choose();
            while (!closing)
            {
                if (again) { Choose(); continue; }
                int now = keys | pressed;      // short presses count too
                pressed = 0;
                board.Send(now);
                long waited;
                if (board.Listen(out waited) != '.') throw new Exception("the chip stopped");
                frames++;
                speaker.Play();
                double time = watch.Elapsed.TotalSeconds;
                string text = null;
                if (time - shown > 1)
                {
                    double each = (double)(board.Chip.Ticks - ticks) / frames;
                    text = string.Format(CultureInfo.InvariantCulture,
                        "{0}   |   {1:0} pictures a second, {2:#,0} ticks each   |   {3:0.0} million chip ticks a second",
                        title, frames / (time - shown), each, (board.Chip.Ticks - ticks) / (time - shown) / 1e6);
                    shown = time;
                    frames = 0;
                    ticks = board.Chip.Ticks;
                }
                if (text != null) BeginInvoke((Action)delegate { Text = text; });
                next = Math.Max(next + 1 / 30.0, time - 0.1);
                // If there is time left, show this picture before resting.
                if (next > watch.Elapsed.TotalSeconds) board.FinishDrawing();
                double rest = next - watch.Elapsed.TotalSeconds;
                if (rest > 0) Thread.Sleep((int)(rest * 1000));
            }
        }
        catch (Exception e)
        {
            if (!closing) try { BeginInvoke((Action)delegate { MessageBox.Show(this, e.Message); Close(); }); }
                          catch (InvalidOperationException) { }
        }
    }

    protected override void OnPaint(PaintEventArgs e)
    {
        if (choosing)
        {
            string text = "Which game?\n\n";
            for (int i = 0; i < menu.Length; i += 2)
                text += (menu[i] == "1" ? "\u2190" : "\u2192") + "   " + menu[i + 1] + "\n";
            using (Font font = new Font("Segoe UI", ClientSize.Height / 22f, GraphicsUnit.Pixel))
                e.Graphics.DrawString(text, font, Brushes.White, ClientSize.Width / 4f, ClientSize.Height / 4f);
            return;
        }
        e.Graphics.InterpolationMode = InterpolationMode.NearestNeighbor;
        e.Graphics.PixelOffsetMode = PixelOffsetMode.Half;
        float zoom = Math.Min((float)ClientSize.Width / board.Width, (float)ClientSize.Height / board.Height);
        float w = board.Width * zoom, h = board.Height * zoom;
        lock (bitmap) e.Graphics.DrawImage(bitmap, (ClientSize.Width - w) / 2, (ClientSize.Height - h) / 2, w, h);
    }
}

static class TurboT2
{
    // talk: file with bytes, how many to send at a time, how many answers, file for pictures, then
    // files for the flash chip, the screen and the sound (or -), ticks to rest, dots of the screen,
    // and answers to the loader's questions
    static int Talk(Board board, string[] a)
    {
        string[] bytes = File.ReadAllLines(a[6]);
        int size = int.Parse(a[7]), answers = int.Parse(a[8]);
        int[] pixels = new int[board.Width * board.Height];
        byte[] raw = new byte[4 * pixels.Length];
        using (BinaryWriter film = new BinaryWriter(File.Create(a[9])))
        using (BinaryWriter screen = a[11] == "-" ? null : new BinaryWriter(File.Create(a[11])))
        using (BinaryWriter sound = a[12] == "-" ? null : new BinaryWriter(File.Create(a[12])))
        {
            if (a[10] != "-") board.Connect(File.ReadAllBytes(a[10]));
            if (screen != null) board.Connect(screen, int.Parse(a[14]));
            board.Reset();
            if (sound != null) board.Connect(sound);
            board.Note = delegate(int voice, uint note) { Console.WriteLine("NOTE " + voice + " " + note); };
            board.Finished = delegate
            {
                board.Picture(pixels);
                Buffer.BlockCopy(pixels, 0, raw, 0, raw.Length);
                film.Write(raw);
                Console.WriteLine("DRAWN ticks=" + board.DrawTicks);
            };
            // The loader asks which program to load. Listen to its questions, and answer them.
            for (int i = 15; i < a.Length; i++)
            {
                long waited;
                int said;
                do
                {
                    said = board.Listen(out waited);
                    if (said < 0) { Console.WriteLine("PROBLEM stuck=" + board.Chip.Get_stuck()); return 1; }
                    Console.WriteLine("ANSWER " + (char)said + " ticks=" + waited);
                } while (said != '?');
                board.Send(int.Parse(a[i]));
            }
            for (int at = 0; at < bytes.Length; at += size)
            {
                for (int i = 0; i < size; i++) board.Send(int.Parse(bytes[at + i], NumberStyles.HexNumber));
                for (int i = 0; i < answers; i++)
                {
                    long waited;
                    int said = board.Listen(out waited);
                    if (said < 0) { Console.WriteLine("PROBLEM stuck=" + board.Chip.Get_stuck()); return 1; }
                    Console.WriteLine("ANSWER " + (char)said + " ticks=" + waited);
                    if (said == 'E') return 0;
                }
            }
            if (!board.FinishDrawing()) { Console.WriteLine("PROBLEM drawing"); return 1; }
            board.Wait(int.Parse(a[13]));
        }
        Console.WriteLine("ALL ticks=" + board.Chip.Ticks);
        return 0;
    }

    // tell: sends all bytes, then writes down the letters of each story, and when they came. The chip
    // says 4 x how many letters + which story, then the letters. 0 letters: this story is over.
    static int Tell(Board board, string[] a)
    {
        long waited;
        board.Reset();
        if (board.Listen(out waited) != '?') { Console.WriteLine("PROBLEM not ready"); return 1; }
        foreach (string line in File.ReadAllLines(a[6])) board.Send(int.Parse(line, NumberStyles.HexNumber));
        for (int left = int.Parse(a[7]); left > 0; )
        {
            int head = board.Listen(out waited);
            if (head == 255) { Console.WriteLine("PROBLEM the AI engine reported one"); return 1; }
            if (head >= 0 && head < 4) { Console.WriteLine("END " + head + " ticks=" + board.Chip.Ticks); left--; }
            for (int i = 0; i < head >> 2 || head < 0; i++)
            {
                int said = head < 0 ? -1 : board.Listen(out waited);
                if (said < 0) { Console.WriteLine("PROBLEM stuck=" + board.Chip.Get_stuck()); return 1; }
                Console.WriteLine("SAID " + (head & 3) + " " + said + " ticks=" + board.Chip.Ticks);
            }
            Console.Out.Flush();
        }
        return 0;
    }

    // speed: how many pictures, then the keys for the first ones. The check number is made of
    // every pixel and every tick, so two simulators with the same number did the same.
    static int Speed(Board board, string[] a)
    {
        int count = int.Parse(a[6]);
        int[] pixels = new int[board.Width * board.Height];
        ulong check = 1469598103934665603UL;
        long waited, ticks = 0;
        Stopwatch watch = new Stopwatch();
        for (int i = -1; i < count; i++)
        {
            if (i == 0) { watch.Start(); ticks = board.Chip.Ticks; }    // the first one is slower
            board.Send(i + 8 < a.Length ? int.Parse(a[i + 8]) : 0);
            if (board.Listen(out waited) != '.') { Console.WriteLine("PROBLEM stopped"); return 1; }
            watch.Stop();
            board.Picture(pixels);
            foreach (int p in pixels) check = (check ^ (uint)p) * 1099511628211UL;
            check = (check ^ (ulong)waited) * 1099511628211UL;
            if (i >= 0) watch.Start();
        }
        double time = watch.Elapsed.TotalSeconds;
        Console.WriteLine(string.Format(CultureInfo.InvariantCulture,
            "SPEED pictures={0:0.00} ticks={1:0} check={2:x}", count / time, (board.Chip.Ticks - ticks) / time, check));
        return 0;
    }

    [STAThread]
    static int Main(string[] a)
    {
        Board board = new Board(a);
        if (a[5] == "talk") return Talk(board, a);
        if (a[5] == "tell") return Tell(board, a);
        if (a[5] == "speed") return Speed(board, a);
        if (a.Length > 8) board.Connect(File.ReadAllBytes(a[8]));
        List<string> menu = new List<string>();
        for (int i = 9; i < a.Length; i++) menu.Add(a[i]);
        Application.EnableVisualStyles();
        Application.Run(new Screen(board, a[6], double.Parse(a[7], CultureInfo.InvariantCulture), menu.ToArray()));
        return 0;
    }
}
