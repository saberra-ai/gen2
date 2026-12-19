package ai.saberra.gen2.text;

import java.nio.charset.StandardCharsets;

final class NativeSmoke {
    public static void main(String[] args) throws Exception {
        long id = Native.open(args[0].getBytes(StandardCharsets.UTF_8));
        try {
            Native.signals(id, 1, 1, false, true);
            if (!Native.read(id, Native.PLAN).contains("candidates")) throw new AssertionError();
            Native.load(id);
            try {
                Native.start(id, new byte[] {65, 0, 66});
                throw new AssertionError("truncated a prompt");
            } catch (IllegalStateException expected) {
                if (!expected.getMessage().contains("NUL")) throw expected;
            }
            for (int turn = 0; turn < 2; ++turn) {
                Native.start(id, "Say hello 👋".getBytes(StandardCharsets.UTF_8));
                if (turn == 1) Native.cancel(id);
                boolean text = false;
                long deadline = System.nanoTime() + 120_000_000_000L;
                while (true) {
                    if (System.nanoTime() > deadline) throw new AssertionError("timeout");
                    String event = Native.read(id, Native.POLL);
                    if (event == null) { Thread.sleep(10); continue; }
                    if (event.startsWith("{\"finish\"")) break;
                    text |= event.startsWith("{\"text\"");
                }
                String report = Native.read(id, Native.REPORT);
                String analysis = Native.read(id, Native.ANALYSIS);
                if (!analysis.contains(report) || !analysis.contains("\"commits\":[{")
                        || analysis.contains("Say hello") || analysis.contains(args[0]))
                    throw new AssertionError("Invalid analysis");
                if (!report.contains("request_id") || (turn == 0 && !text)
                        || (turn == 1 && !report.contains("Cancelled"))) throw new AssertionError(report);
            }
            Native.signals(id, 3, 3, true, false);
        } finally {
            Native.close(id);
        }
        try {
            Native.cancel(id);
            throw new AssertionError("accepted stale handle");
        } catch (IllegalStateException expected) {
            System.out.println("JNI host passed");
        }
    }
}
