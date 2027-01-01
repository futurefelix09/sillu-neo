// Does the same as test_graphics.v, for the fast simulator: loads commands, draws one
// picture and saves it. Arguments: width, height, two picture files, then for each job
// a file with commands and a file for the result.
using System;
using System.Globalization;
using System.IO;
using System.Text;

static class TurboGraphics
{
    static void Load(Chip chip, string memory, string file)
    {
        int m = chip.Memories[memory];
        string[] lines = File.ReadAllLines(file);
        for (int i = 0; i < lines.Length; i++) chip.Poke(m, i, ulong.Parse(lines[i], NumberStyles.HexNumber));
        chip.Wake();
    }

    static int Main(string[] a)
    {
        int width = int.Parse(a[0]), pixels = width * int.Parse(a[1]);
        string dots = a[2], colours = a[3];
        for (int job = 4; job < a.Length; job += 2)
        {
            Chip chip = new Chip();
            foreach (string name in chip.Memories.Keys)
                if (name.EndsWith(".dots")) Load(chip, name, dots);
                else if (name.EndsWith(".colours")) Load(chip, name, colours);
            Load(chip, "memory", a[job]);
            chip.Set("reset", 1);
            for (int i = 0; i < 3; i++) chip.Tick();
            chip.Set("reset", 0);
            for (int i = 0; i < pixels; i++) chip.Tick();   // it wipes its stamps first
            chip.Set("start", 1);
            chip.Tick();
            chip.Set("start", 0);
            int ticks = 0;
            while (chip.Get("done") == 0 && ticks < 20000000) { chip.Tick(); ticks++; }
            StringBuilder text = new StringBuilder();
            chip.Set("look", 1);
            for (int i = 0; i < pixels; i++)
            {
                chip.Set("look_address", (ulong)(i / width << 10 | i % width));
                chip.Tick();
                text.Append(chip.Now("look_pixel").ToString("x8")).Append('\n');
            }
            File.WriteAllText(a[job + 1], text.ToString());
            Console.WriteLine((chip.Get("done") != 0 ? "FINISHED" : "STUCK") + " ticks=" + ticks);
        }
        return 0;
    }
}
