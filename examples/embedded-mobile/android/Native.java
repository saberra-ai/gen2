package ai.saberra.gen2.text;

import java.nio.charset.StandardCharsets;

final class Native {
    static { System.loadLibrary("gen2_host"); }
    static final int PLAN = 0, POLL = 1, REPORT = 2, ANALYSIS = 3, LOAD_REPORT = 4;

    static native long open(byte[] path);
    static native long openCatalog(byte[] json);
    static native void load(long id);
    static native void start(long id, byte[] prompt);
    static native void cancel(long id);
    static native void close(long id);
    static native void signals(long id, int memory, int thermal, boolean saving, boolean foreground);
    private static native byte[] receive(long id, int operation);

    static String read(long id, int operation) {
        byte[] bytes = receive(id, operation);
        return bytes == null ? null : new String(bytes, StandardCharsets.UTF_8);
    }
}
