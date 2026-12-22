using Godot;
using Gen2;
using System;
using System.Diagnostics;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;

public partial class Village : Control {
    private readonly Gen2Chat chat = new();
    private readonly LineEdit question = new() { MaxLength = 96, PlaceholderText = "Ask about the village..." };
    private readonly Label response = new() { AutowrapMode = TextServer.AutowrapMode.WordSmart, ClipText = true };
    private readonly Stopwatch clock = Stopwatch.StartNew();
    private readonly Process process = Process.GetCurrentProcess();
    private readonly float[] history = new float[80];
    private Task<Conversations> loading;
    private Conversations conversations;
    private Session current;
    private Town town;
    private Resident Person => town.People[selected];
    private int selected, hover = -1;
    private string path, message, reply, sent;
    private bool smoke, busy;
    private double sampleStart, turnStart, fps, rss, rate;
    private int frames, turnFrames, checks, target, totalTokens, totalFrames, finishDelay;
    private double totalSeconds, maxRss;
    private Button buy, sell, talk, gossip;

    public override void _Ready() {
        smoke = OS.GetCmdlineUserArgs().Contains("--smoke");
        target = OS.GetCmdlineUserArgs().Contains("--all") ? 100 : 2;
        path = ProjectSettings.GlobalizePath(smoke ? $"user://test-{Guid.NewGuid()}.json" : "user://town.json");
        try {
            town = Town.Read(path);
        } catch (Exception e) {
            GD.PrintErr(e.Message);
            GetTree().Quit(1);
            return;
        }
        AddChild(chat);
        chat.EventJson += Receive;
        chat.Failed += Fail;
        Place(response, 872, 264, 348, 151);
        response.AddThemeColorOverride("font_color", Ink);
        response.AddThemeFontSizeOverride("font_size", 18);
        Place(question, 864, 438, 280, 42);
        question.TextSubmitted += _ => Ask();
        talk = ActionButton("Ask", 1152, 438, 84, Ask);
        buy = ActionButton("", 864, 542, 182, () => {
            if (town.Buy(Person)) Record($"Bought {Town.Goods[Person.Makes]} for 2 coins.");
        });
        sell = ActionButton("", 1054, 542, 182, () => {
            if (town.Sell(Person)) Record($"Sold {Town.Goods[Person.Wants]} for 3 coins.");
        });
        gossip = ActionButton("Exchange gossip", 864, 603, 372, () => Record(town.Gossip(Person)));
        Select(0);
        var model = OS.GetEnvironment("PIO_TEST_MODEL");
        message = "Loading one local model...";
        if (model.Length > 0) loading = Task.Run(() => new Conversations(model));
        else Fail("Set PIO_TEST_MODEL for local chat.");
        if (smoke) {
            try { CheckEconomy(); }
            catch (Exception e) { Fail(e.Message); }
        }
    }

    private void Place(Control item, float x, float y, float width, float height) {
        item.Position = new Vector2(x, y);
        item.Size = new Vector2(width, height);
        AddChild(item);
    }

    private Button ActionButton(string text, float x, float y, float width, Action onClick) {
        var button = new Button { Text = text, FocusMode = FocusModeEnum.None };
        var style = new StyleBoxFlat { BgColor = new Color("245d56") };
        style.SetCornerRadiusAll(8);
        button.AddThemeStyleboxOverride("normal", style);
        button.Pressed += onClick;
        Place(button, x, y, width, 42);
        return button;
    }

    private void Select(int index) {
        if (busy) return;
        selected = index;
        response.Text = Person.Talks > 0 ? Person.LastReply :
            $"Welcome! I make {Town.Goods[Person.Makes]}. Bring me {Town.Goods[Person.Wants]} and I'll pay three coins.";
        Refresh();
    }

    private void Refresh() {
        talk.Disabled = busy || conversations == null;
        question.Editable = !talk.Disabled;
        gossip.Disabled = busy;
        buy.Text = $"Buy {Town.Goods[Person.Makes]}  ·  2";
        buy.Disabled = busy || town.Coins < 2 || Person.Stock == 0;
        sell.Text = $"Sell {Town.Goods[Person.Wants]}  ·  3";
        sell.Disabled = busy || town.Bag[Person.Wants] == 0;
    }

    private void Record(string text) {
        response.Text = text;
        try { town.Save(path); }
        catch (Exception e) { Fail("Save failed. " + e.Message); }
        Refresh();
    }

    private void Ask() {
        if (talk.Disabled || chat.IsBusy) return;
        busy = true;
        sent = question.Text.Trim();
        if (sent.Length == 0) sent = "Tell me a local secret.";
        question.Clear();
        question.ReleaseFocus();
        reply = "";
        response.Text = "Thinking...";
        Refresh();
        try {
            current = conversations.Begin(selected);
            turnStart = clock.Elapsed.TotalSeconds;
            turnFrames = 0;
            chat.BeginTurn(current, Person.Prompt(sent), smoke ? 12u : 48u);
        } catch (Exception e) { Fail(e.Message); }
    }

    private void Receive(string json) {
        using var parsed = JsonDocument.Parse(json);
        if (parsed.RootElement.TryGetProperty("text", out var text)) {
            reply += text.GetString();
            response.Text = reply;
            return;
        }
        var seconds = clock.Elapsed.TotalSeconds - turnStart;
        using var report = JsonDocument.Parse(current.Report());
        int tokens = report.RootElement.GetProperty("completion_tokens").GetInt32();
        rate = tokens / seconds;
        Person.LastQuestion = sent;
        Person.LastReply = reply;
        Person.Talks++;
        busy = false;
        Record(reply);
        if (!smoke) return;
        var restored = Town.Read(path);
        if (tokens <= 0 || reply.Length == 0 || restored.People[selected].LastReply != reply ||
            restored.People.Count(p => p.Talks == 1) != checks + 1 ||
            restored.People.Any(p => p.Talks > 1)) {
            Fail("Conversation persistence failed");
            return;
        }
        process.Refresh();
        GD.Print(FormattableString.Invariant($"BROOKBELL residents={restored.People.Length} id={selected} tokens={tokens} seconds={seconds:F3} tokens_per_second={rate:F2} frames={turnFrames} fps={turnFrames/seconds:F1} rss_mib={process.WorkingSet64 / 1048576.0:F1}"));
        totalSeconds += seconds;
        totalTokens += tokens;
        totalFrames += turnFrames;
        maxRss = Math.Max(maxRss, process.WorkingSet64 / 1048576.0);
        if (++checks == target) {
            GD.Print(FormattableString.Invariant($"BROOKBELL_SUMMARY turns={checks} tokens={totalTokens} seconds={totalSeconds:F3} tokens_per_second={totalTokens/totalSeconds:F2} fps={totalFrames/totalSeconds:F1} max_sampled_rss_mib={maxRss:F1}"));
            finishDelay = 2;
        }
    }

    private void FinishSmoke() {
        string capture = OS.GetEnvironment("BROOKBELL_CAPTURE");
        if (capture.Length > 0) {
            var error = GetViewport().GetTexture().GetImage().SavePng(capture);
            if (error != Error.Ok) {
                Fail("Cannot save village screenshot");
                return;
            }
        }
        System.IO.File.Delete(path);
        GetTree().Quit();
    }

    private void Fail(string detail) {
        GD.PrintErr(detail);
        busy = false;
        message = detail;
        response.Text = detail;
        Refresh();
        if (smoke) {
            checks = target;
            GetTree().Quit(1);
        }
    }

    public override void _Process(double delta) {
        if (town == null) return;
        if (finishDelay > 0 && --finishDelay == 0) {
            FinishSmoke();
            return;
        }
        if (loading?.IsCompleted == true) {
            var task = loading;
            loading = null;
            try {
                conversations = task.GetAwaiter().GetResult();
                message = "1 model   /   100 sessions";
                Refresh();
            } catch (Exception e) { Fail(e.Message); }
        }
        if (busy) turnFrames++;
        else if (smoke && conversations != null && checks < target && !chat.IsBusy) {
            Select(target == 100 ? checks : checks == 0 ? 0 : 99);
            Ask();
        }
        double now = clock.Elapsed.TotalSeconds;
        frames++;
        if (now - sampleStart >= 0.25) {
            fps = frames / (now - sampleStart);
            sampleStart = now;
            frames = 0;
            process.Refresh();
            rss = process.WorkingSet64 / 1048576.0;
            Array.Copy(history, 1, history, 0, history.Length - 1);
            history[^1] = (float)fps;
        }
        if (smoke && now > 180) Fail("Village smoke test timed out");
        QueueRedraw();
    }

    public override void _ExitTree() {
        chat.Stop();
        conversations?.Dispose();
        if (loading != null) _ = loading.ContinueWith(t => {
            if (t.IsCompletedSuccessfully) t.Result.Dispose();
        });
        process.Dispose();
    }

    private void CheckEconomy() {
        var a = town.People[0];
        var b = town.People[99];
        if (town.People.Select(p => p.Name).Distinct().Count() != 100 ||
            town.Sell(a) || !town.Buy(a) || !town.Sell(town.People[4]) || town.Coins != 11)
            throw new InvalidOperationException("Trade invariant failed");
        town.Gossip(a);
        town.Gossip(b);
        town.Save(path);
        var saved = Town.Read(path);
        if (saved.People[99].Rumor != 0 || saved.Coins != 11 || saved.Heard.Count(v => v) != 2)
            throw new InvalidOperationException("Save round trip failed");
    }
}
