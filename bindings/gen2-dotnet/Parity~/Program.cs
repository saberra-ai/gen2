using System;
using System.IO;
using Gen2;

bool media = args.Length == 4;
using var model = new Session(args[0], media ? 6144UL : 4096UL, 2048, projector: media ? args[2] : null);
model.Update(new Signals { Memory = 1, Thermal = 1, Foreground = 1 });
try { model.NewSession(); throw new Exception("expected idle"); }
catch (Gen2Exception e) when (e.Code == 5) {}
Console.WriteLine(model.Explain());
model.Load();
Console.WriteLine(model.LoadReport());
using var chat = model.NewSession();
model.Dispose();
if (media && args[1] == "--audio") {
    using var input = new BinaryReader(File.OpenRead(args[3]));
    if (input.BaseStream.Length % 4 != 0) throw new InvalidDataException("Invalid PCM size");
    var pcm = new float[input.BaseStream.Length / 4];
    for (int i = 0; i < pcm.Length; i++) pcm[i] = input.ReadSingle();
    chat.StartMedia(32, MediaMode.Transcribe, pcm: pcm);
    Drain(chat);
    using var speech = chat.NewSession();
    speech.StartMedia(128, MediaMode.Speak, prompt: "Good morning.");
    Drain(speech);
    return;
}
if (media) chat.StartMedia(8, prompt: args[1], image: args[3]);
else {
    chat.PrepareOpening();
    chat.Withdraw();
    chat.StartGreedy(args[1], 8);
}
Drain(chat);

static void Drain(Session chat) {
    if (chat.Invocation() == 0) throw new Exception("missing invocation");
    while (true) {
        var e = chat.Next();
        Console.WriteLine(e.Json);
        if (e.Done) break;
    }
    Console.WriteLine(chat.Report());
    Console.WriteLine(chat.ExplainAnalyze());
}
