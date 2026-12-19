package ai.saberra.gen2.text;

import java.nio.charset.StandardCharsets;

final class NativeSmoke {
    public static void main(String[] args) throws Exception {
        String catalog = "{\"models\":[{\"id\":\"missing\",\"path\":\"/missing/absent.gguf\"},"
            + "{\"id\":\"other\",\"path\":\"/missing/other.gguf\",\"quality\":50}],\"min_quality\":80}";
        long denied = Native.openCatalog(catalog.getBytes(StandardCharsets.UTF_8));
        try {
            String plan = Native.read(denied, Native.PLAN);
            if (!plan.contains("\"selected\":null") || !plan.contains("BelowQualityFloor")
                    || !plan.contains("MissingEvidence") || plan.contains(".gguf"))
                throw new AssertionError("Invalid catalog preview");
        } finally {
            Native.close(denied);
        }
        long blocked = Native.open(args[0].getBytes(StandardCharsets.UTF_8));
        try {
            Native.signals(blocked, 3, 1, false, true);
            Native.load(blocked);
            throw new AssertionError("loaded under pressure");
        } catch (IllegalStateException expected) {
            String refusal = Native.read(blocked, Native.LOAD_REPORT);
            if (!refusal.contains("MemoryPressure") || refusal.contains(args[0]))
                throw new AssertionError("Invalid refusal");
        } finally {
            Native.close(blocked);
        }
        long id = Native.open(args[0].getBytes(StandardCharsets.UTF_8));
        try {
            Native.signals(id, 1, 1, false, true);
            if (!Native.read(id, Native.PLAN).contains("candidates")) throw new AssertionError();
            Native.load(id);
            String load = Native.read(id, Native.LOAD_REPORT);
            if (!load.contains("\"commits\":[{") || !load.contains("\"failure_code\":null") || load.contains(args[0]))
                throw new AssertionError("Invalid load report");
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
