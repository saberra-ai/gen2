using System;
using System.Collections.Concurrent;
using System.Threading;
using System.Threading.Tasks;

namespace Gen2 {
    // One background turn. Drain on the engine thread once per frame.
    public sealed class Generation : IDisposable {
        private readonly CancellationTokenSource stop = new CancellationTokenSource();
        private readonly ConcurrentQueue<string> events = new ConcurrentQueue<string>();
        private readonly Task worker;

        public Generation(string path, string prompt, uint tokens, ulong budgetMB, uint context) {
            var cancellation = stop.Token;
            worker = Task.Run(() => {
                using (var session = new Session(path, budgetMB, context)) {
                    if (cancellation.IsCancellationRequested) return;
                    session.Load();
                    Run(session, prompt, tokens, cancellation);
                }
            });
        }

        // The owner retains the loaded session for the next turn.
        public Generation(Session session, string prompt, uint tokens) {
            var cancellation = stop.Token;
            worker = Task.Run(() => Run(session, prompt, tokens, cancellation));
        }

        private void Run(Session session, string prompt, uint tokens, CancellationToken cancellation) {
            if (cancellation.IsCancellationRequested) return;
            session.StartGreedy(prompt, tokens);
            var token = session.Invocation();
            using (cancellation.Register(() => {
                try { session.Cancel(token); }
                catch (Gen2Exception e) when (e.Code == 5) {}
            })) {
                while (true) {
                    var next = session.Next();
                    events.Enqueue(next.Json);
                    if (next.Done) break;
                }
            }
        }

        public bool Drain(Action<string> emit) {
            bool finished = worker.IsCompleted;
            while (events.TryDequeue(out var item)) emit(item);
            if (finished) worker.GetAwaiter().GetResult();
            return finished;
        }

        public void Dispose() {
            stop.Cancel();
        }
    }
}
