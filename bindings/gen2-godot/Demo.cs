using Godot;

public partial class Demo : Node {
    public override void _Ready() {
        var chat = new Gen2Chat { ModelPath = OS.GetEnvironment("PIO_TEST_MODEL") };
        AddChild(chat);
        chat.Failed += error => {
            GD.PrintErr(error);
            GetTree().Quit(1);
        };
        chat.EventJson += json => {
            GD.Print(json);
            if (Json.ParseString(json).AsGodotDictionary().ContainsKey("finish"))
                GetTree().Quit();
        };
        chat.Begin("Say hi 🌍", 8);
    }
}
