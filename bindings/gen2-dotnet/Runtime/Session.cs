using System;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;

namespace Gen2 {
    [StructLayout(LayoutKind.Sequential)]
    internal struct Result {
        internal int Code;
        internal ulong Value;
        internal ulong Check() {
            if (Code != 0) throw new Gen2Exception(Code);
            return Value;
        }
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct Signals {
        public uint Memory, Thermal, PowerSaving, Foreground, Paused;
    }

    public sealed class Gen2Exception : Exception {
        public int Code { get; }
        internal Gen2Exception(int code) : base($"Gen2 status {code}") { Code = code; }
    }

    public enum MediaMode : uint { Answer, Transcribe, Speak }

    public sealed class Session : IDisposable {
        private long handle;
        private ulong Id => (ulong)Interlocked.Read(ref handle);

        public Session(string model, ulong budgetMB, uint context, bool catalog = false, string projector = null) {
            if (Native.gen2_abi_version() != 1 || Native.gen2_v1_schema_version() != 1)
                throw new NotSupportedException("Gen2 requires ABI and schema v1");
            Input(model);
            if (catalog && projector != null) throw new ArgumentException("Cannot combine catalog and projector");
            handle = (long)(projector != null ? Native.gen2_v1_open_projector(model, Input(projector), budgetMB, context)
                                   : catalog ? Native.gen2_v1_open_catalog(model, budgetMB, context)
                                   : Native.gen2_v1_open(model, budgetMB, context)).Check();
        }
        private Session(ulong id) { handle = (long)id; }

        private static string Input(string text) {
            if (text == null || text.Contains("\0")) throw new ArgumentException("Invalid Gen2 input");
            return text;
        }
        public void Dispose() {
            var id = Interlocked.Exchange(ref handle, 0);
            if (id != 0) Native.gen2_v1_close((ulong)id);
        }

        private delegate Result Reader(ulong handle, byte[] buffer, UIntPtr cap);
        private (string Json, bool Done) Read(Reader fn, bool stream = false) {
            var buffer = new byte[256];
            while (true) {
                var r = fn(Id, buffer, (UIntPtr)buffer.Length);
                if (r.Code == 4) {
                    buffer = new byte[checked((int)r.Value)];
                } else if (stream && r.Code == 1) {
                    var wait = Native.gen2_v1_wait(Id, 250);
                    if (wait.Code != 1) wait.Check();
                } else {
                    if (!stream || (r.Code != 2 && r.Code != 3)) r.Check();
                    return (Encoding.UTF8.GetString(buffer, 0, checked((int)r.Value - 1)), r.Code == 3);
                }
            }
        }
        public string Explain() => Read(Native.gen2_v1_explain).Json;
        public string LoadReport() => Read(Native.gen2_v1_load_report).Json;
        public string Report() => Read(Native.gen2_v1_report).Json;
        public string ExplainAnalyze() => Read(Native.gen2_v1_explain_analyze).Json;
        public void Load() => Native.gen2_v1_load(Id).Check();
        public Session NewSession() => new Session(Native.gen2_v1_new_session(Id).Check());
        public void Update(Signals sample) => Native.gen2_v1_signals(Id, sample).Check();
        public void PrepareMessage(string prompt) => Native.gen2_v1_prepare_message(Id, Input(prompt)).Check();
        public void PrepareOpening() => Native.gen2_v1_prepare_opening(Id).Check();
        public string Preparation() => Read(Native.gen2_v1_preparation).Json;
        public void Withdraw() => Native.gen2_v1_withdraw(Id).Check();
        public bool Start(string prompt, uint tokens) => Native.gen2_v1_start(Id, Input(prompt), tokens).Check() != 0;
        public bool StartGreedy(string prompt, uint tokens, uint lookupUs = 0) =>
            Native.gen2_v1_start_greedy(Id, Input(prompt), tokens, lookupUs).Check() != 0;
        public void StartMedia(uint tokens, MediaMode mode = MediaMode.Answer, string prompt = null,
                               string image = null, float[] pcm = null) {
            Native.gen2_v1_start_media(Id, prompt == null ? null : Input(prompt), image == null ? null : Input(image),
                                       pcm, (UIntPtr)(pcm?.Length ?? 0), (uint)mode, tokens).Check();
        }
        public ulong Invocation() => Native.gen2_v1_invocation(Id).Check();
        public void Cancel(ulong token) => Native.gen2_v1_cancel_invocation(Id, token).Check();
        public (string Json, bool Done) Next() => Read(Native.gen2_v1_poll, true);
    }
}
