using System;
using Gen2;

// The bank owns the model. Each resident gets a separate native history.
internal sealed class Conversations : IDisposable {
    private readonly Session model;
    private readonly Session[] sessions = new Session[100];
    private readonly int[] turns = new int[100];

    public Conversations(string path) {
        model = new Session(path, 4096, 2048);
        try {
            model.Load();
            for (int i = 0; i < sessions.Length; i++) sessions[i] = model.NewSession();
        } catch {
            Dispose();
            throw;
        }
    }

    public Session Begin(int id) {
        if (turns[id] >= 3) {
            var next = model.NewSession();
            sessions[id].Dispose();
            sessions[id] = next;
            turns[id] = 0;
        }
        turns[id]++;
        return sessions[id];
    }

    public void Dispose() {
        foreach (var session in sessions) session?.Dispose();
        model.Dispose();
    }
}
