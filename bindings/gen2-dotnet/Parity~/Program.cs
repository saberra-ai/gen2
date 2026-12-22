using System;
using Gen2;

using var model = new Session(args[0], 4096, 2048);
try { model.NewSession(); throw new Exception("expected idle"); }
catch (Gen2Exception e) when (e.Code == 5) {}
Console.WriteLine(model.Explain());
model.Load();
Console.WriteLine(model.LoadReport());
using var chat = model.NewSession();
model.Dispose();
chat.StartGreedy(args[1], 8);
if (chat.Invocation() == 0) throw new Exception("missing invocation");
while (true) {
    var e = chat.Next();
    Console.WriteLine(e.Json);
    if (e.Done) break;
}
Console.WriteLine(chat.Report());
Console.WriteLine(chat.ExplainAnalyze());
