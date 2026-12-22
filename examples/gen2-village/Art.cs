using Godot;
using System;
using System.Linq;

public partial class Village {
    private static readonly Color Ink = new("193f3d");
    private static readonly Color Paper = new("fff7df");
    private static readonly Color Mint = new("a4e5bb");
    private static readonly Color Gold = new("ffcc75");
    private static readonly Color[] Coats = [new("d65a4c"), new("e5a22d"), new("567cca"), new("408a68"), new("9760b3")];
    private static readonly Color[] Skin = [new("ffc996"), new("df925f"), new("a65c42"), new("ffdbb1")];
    private static readonly Color[] Hair = [new("553731"), new("a04b2e"), new("2a3645"), new("7f5539")];
    private static readonly Color[] Leaves = [new("629a56"), new("75ad55"), new("53925a")];

    private double time;

    private void Box(float x, float y, float w, float h, Color color) =>
        DrawRect(new Rect2(x, y, w, h), color);

    private void Caption(string text, float x, float y, int size, Color color, float width = -1) =>
        DrawString(ThemeDB.FallbackFont, new Vector2(x, y), text, HorizontalAlignment.Left, width, size, color);

    private static Vector2 Home(int i) {
        int col = i % 10;
        int row = i / 10;
        float x = 65 + 72 * col + (col >= 5 ? 66 : 0) + (row % 2 == 0 ? 0 : 12);
        float y = 151 + row * 54 + (i % 3 - 1) * 5;
        return new Vector2(x, y);
    }

    private Vector2 PositionOf(int i) {
        float dx = 6 * MathF.Sin((float)time * 0.68f + i * 5);
        float dy = 4 * MathF.Sin((float)time + i * 2);
        return Home(i) + new Vector2(MathF.Round(dx), MathF.Round(dy));
    }

    private int Hit(Vector2 point) {
        for (int i = 0; i < town.People.Length; i++)
            if (point.DistanceSquaredTo(PositionOf(i)) <= 22 * 22) return i;
        return -1;
    }

    public override void _GuiInput(InputEvent e) {
        if (busy || town == null) return;
        if (e is InputEventMouseMotion motion) hover = Hit(motion.Position);
        if (e is InputEventMouseButton { Pressed: true, ButtonIndex: MouseButton.Left } click) {
            int id = Hit(click.Position);
            if (id >= 0) {
                question.ReleaseFocus();
                Select(id);
            }
        }
    }

    public override void _UnhandledKeyInput(InputEvent e) {
        if (busy || question.HasFocus() || e is not InputEventKey { Pressed: true } key) return;
        switch (key.Keycode) {
            case Key.Left: Select((selected + 99) % 100); break;
            case Key.Right: Select((selected + 1) % 100); break;
            case Key.Up: Select((selected + 90) % 100); break;
            case Key.Down: Select((selected + 10) % 100); break;
            case Key.Enter: if (question.Editable) question.GrabFocus(); break;
            case Key.G: gossip.EmitSignal(BaseButton.SignalName.Pressed); break;
        }
    }

    private void Figure(int id, Vector2 center, float scale) {
        float x = center.X, y = center.Y;
        var coat = Coats[town.People[id].Makes];
        var skin = Skin[(id * 7 + id / 10) % Skin.Length];
        var hair = Hair[(id / 3) % Hair.Length];
        void Pixel(int u, int v, int width, int height, Color color) =>
            Box(x + u * scale, y + v * scale, width * scale, height * scale, color);
        Pixel(-4, 6, 8, 2, new Color(0, 0.16f, 0.12f, 0.24f));
        Pixel(-3, 4, 2, 3, Ink);
        Pixel(1, 4, 2, 3, Ink);
        Pixel(-4, 0, 8, 5, Ink);
        Pixel(-3, 0, 6, 4, coat);
        Pixel(-5, 1, 2, 2, skin);
        Pixel(3, 1, 2, 2, skin);
        Pixel(-2, 0, 4, 1, Paper);
        Pixel(-4, -6, 8, 6, hair);
        Pixel(-3, -5, 6, 5, skin);
        Pixel(-2, -3, 1, 1, Ink);
        Pixel(1, -3, 1, 1, Ink);
        Pixel(-3, -7, 6, 2, hair);
        if (id % 3 == 0) {
            Pixel(-5, -6, 10, 1, Ink);
            Pixel(-4, -7, 8, 1, coat);
            Pixel(-3, -8, 6, 1, coat);
        } else if (id % 3 == 1) {
            Pixel(-5, -5, 2, 5, hair);
            Pixel(3, -5, 2, 5, hair);
            Pixel(2, -6, 2, 2, Gold);
        } else {
            Pixel(-3, -5, 3, 1, hair);
            Pixel(-1, -8, 2, 2, hair);
        }
    }

    private void Tree(float x, float y, int i) {
        Box(x - 7, y - 2, 14, 3, new Color("7da85d"));
        Box(x - 2, y - 10, 4, 10, new Color("795439"));
        DrawCircle(new Vector2(x, y - 12), 10, new Color("36775b"));
        DrawCircle(new Vector2(x, y - 16), 10, Leaves[i % 3]);
        DrawCircle(new Vector2(x - 3, y - 20), 5, new Color("a6ca60"));
    }

    private void House(float x, float y, int i) {
        Box(x - 17, y - 2, 34, 5, new Color("89a758"));
        Box(x - 14, y - 21, 28, 21, new Color("a06e47"));
        Box(x - 12, y - 20, 24, 18, Paper);
        Box(x + 6, y - 33, 5, 12, new Color("845947"));
        Box(x - 4, y - 12, 8, 12, new Color("795439"));
        Box(x + 1, y - 7, 2, 2, Gold);
        Box(x - 11, y - 13, 5, 5, Ink);
        Box(x + 6, y - 13, 5, 5, Ink);
        for (int k = 0; k < 5; k++)
            Box(x - 18 + 3 * k, y - 19 - 3 * k, 36 - 6 * k, 4, k == 0 ? Ink : Coats[i % 5]);
    }

    private void Landscape() {
        var scenery = new System.Random(241);
        Box(24, 112, 796, 554, new Color("b1ce73"));
        for (int i = 0; i < 560; i++) {
            int x = scenery.Next(28, 812), y = scenery.Next(116, 663);
            Box(x, y, 4, 2, i % 7 == 0 ? Paper : new Color("93b964"));
            if (i % 7 == 0) Box(x + 2, y - 2, 2, 3, Gold);
        }
        for (int row = 0; row < 10; row++) {
            float y = 158 + row * 54;
            Box(24, y, 796, 15, new Color("cad47a"));
            Box(24, y + 2, 796, 10, new Color("e4d196"));
        }
        for (int k = 0; k < 138; k++) {
            float x = 421 + 10 * MathF.Sin(k * 0.073f), y = 112 + 4 * k;
            Box(x - 32, y, 64, 4, new Color("7da960"));
            Box(x - 29, y, 58, 4, new Color("4e9fa0"));
            Box(x - 24, y, 48, 4, new Color("7bcacc"));
            if (k % 5 == 0) Box(x + (k % 17) - 14, y, 12, 2, new Color("b9eddb"));
        }
        foreach (int row in new[] { 1, 4, 7 }) {
            float y = 151 + row * 54;
            Box(378, y, 86, 24, new Color("795439"));
            for (int n = 0; n < 10; n++) Box(381 + 8 * n, y + 2, 7, 18, new Color("dfa467"));
        }
        for (int row = 0; row < 10; row++) {
            for (int col = 0; col < 9; col++) {
                if (col == 4) continue;
                int id = row * 10 + col;
                var p = Home(id) + new Vector2(36, 7);
                if ((id * 7 + 3 * row) % 5 == 1) House(p.X, p.Y, row + col);
                else if (id % 3 != 0) Tree(p.X, p.Y, id);
            }
        }
        for (int i = 0; i < 100; i++) {
            var p = PositionOf(i);
            if (i == selected || i == hover) {
                DrawCircle(p, 23, Ink);
                DrawCircle(p, 20, i == selected ? Gold : Paper);
            }
            Figure(i, p, 2);
            if (town.People[i].Talks > 0) DrawCircle(p + new Vector2(11, -12), 4, Ink);
        }
        if (hover >= 0) {
            var p = PositionOf(hover);
            float x = Math.Clamp(p.X - 62, 24, 696);
            Box(x, p.Y - 48, 124, 24, Ink);
            Caption(town.People[hover].Name, x + 9, p.Y - 30, 15, Paper);
        }
    }

    public override void _Draw() {
        if (town == null) return;
        time = clock.Elapsed.TotalSeconds;

        Box(0, 0, 1280, 800, Ink);
        Caption("Brookbell", 26, 55, 38, Paper);
        Caption("Pick a villager or use the arrow keys. Collect all ten rumors.", 27, 86, 17, Mint);
        Caption($"{town.Coins} coins", 669, 52, 24, Gold);
        int learned = town.Heard.Count(x => x);
        Caption(learned == 10 ? "Village chronicler!" : $"{learned} / 10 rumors", 669, 83, 17, Paper);
        Landscape();
        Box(840, 24, 416, 752, Paper);
        Box(840, 24, 416, 8, Coats[Person.Makes]);
        Box(864, 57, 88, 88, new Color("ebdfbd"));
        Figure(selected, new Vector2(908, 101), 5);
        Caption(Person.Name, 970, 91, 29, Ink);
        Caption($"{Person.Trade}   ·   No. {selected + 1:000}", 970, 124, 17, Ink);
        Caption($"Chats  {Person.Talks}     /     Deals  {Person.Deals}     /     Stock  {Person.Stock}", 864, 185, 17, Ink);
        Box(864, 208, 372, 1, new Color("ccbd98"));
        Caption(busy ? "SPEAKING" : "VILLAGE TALK", 864, 245, 15, Ink);
        Caption("MARKET", 864, 521, 15, Ink);
        Caption("YOUR SATCHEL", 864, 692, 15, Ink);
        for (int i = 0; i < 5; i++) {
            Caption(Town.Goods[i], 864 + 76 * i, 721, 15, Ink);
            Caption(town.Bag[i].ToString(), 864 + 76 * i, 750, 19, Ink);
        }
        Caption(message, 26, 708, 17, Mint, 770);
        Caption($"{fps:F0} FPS", 26, 757, 23, Paper);
        Caption($"{rss:F0} MiB RSS", 170, 757, 21, Paper);
        Caption($"{rate:F1} tok/s", 360, 757, 21, Paper);
        Caption("FPS   /   LAST 20 S", 502, 695, 13, Mint);
        for (int i = 0; i < history.Length; i++) {
            float height = Math.Min(58, history[i] * 0.8f);
            Box(501 + 4 * i, 762 - height, 3, height, Mint);
        }
    }
}
