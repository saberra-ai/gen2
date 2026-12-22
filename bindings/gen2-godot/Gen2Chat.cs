using Godot;
using Gen2;

[GlobalClass]
public partial class Gen2Chat : Node {
    [Export] public string ModelPath { get; set; } = "";
    [Signal] public delegate void EventJsonEventHandler(string json);
    [Signal] public delegate void FailedEventHandler(string message);
    private Generation active;

    public void Begin(string prompt, int tokens = 128) {
        Stop();
        if (tokens <= 0) throw new System.ArgumentOutOfRangeException(nameof(tokens));
        active = new Generation(ProjectSettings.GlobalizePath(ModelPath), prompt, (uint)tokens, 4096, 2048);
    }

    internal bool IsBusy => active != null;

    internal void BeginTurn(Session session, string prompt, uint tokens) {
        if (active != null) throw new System.InvalidOperationException("Turn in progress");
        active = new Generation(session, prompt, tokens);
    }

    public void Stop() {
        active?.Dispose();
        active = null;
    }

    public override void _Process(double delta) {
        var current = active;
        if (current == null) return;
        try {
            if (current.Drain(json => {
                if (active == current) EmitSignal(SignalName.EventJson, json);
            }) && active == current) Stop();
        } catch (System.Exception e) {
            if (active == current) Stop();
            EmitSignal(SignalName.Failed, e.Message);
        }
    }

    public override void _ExitTree() => Stop();
}
