import ai.gen2.AndroidSignals;
import ai.gen2.Event;
import ai.gen2.Session;
import ai.gen2.Signals;
import org.json.JSONObject;

public final class DeviceSmoke {
    public static void main(String[] args) {
        try {
            run(args);
        } catch (Throwable failure) {
            failure.printStackTrace(System.err);
            System.exit(1);
        }
    }

    private static void run(String[] args) throws Exception {
        System.setProperty("jna.library.path", args[0]);
        Signals sample = AndroidSignals.sample(Integer.parseInt(args[1]), Boolean.parseBoolean(args[2]), 0, true);
        // explain() freezes the request observation, so each case needs a fresh plan.
        try (Session probe = Session.Companion.open(args[0] + "/model.gguf", 4096, 256, false, null)) {
            probe.update(AndroidSignals.sample(3, true, 0, true));
            JSONObject simulated = new JSONObject(probe.explain()).getJSONObject("host");
            if (!simulated.getString("thermal").equals("Critical") || !simulated.getBoolean("power_saving")) {
                throw new AssertionError(simulated.toString());
            }
            System.out.println("Gen2 simulated " + simulated);
        }
        try (Session model = Session.Companion.open(args[0] + "/model.gguf", 4096, 256, false, null)) {
            model.update(sample);
            JSONObject host = new JSONObject(model.explain()).getJSONObject("host");
            String[] levels = {"Unknown", "Nominal", "Fair", "Serious", "Critical"};
            if (!levels[sample.thermal].equals(host.getString("thermal"))
                    || (sample.powerSaving == 1) != host.getBoolean("power_saving")) {
                throw new AssertionError(host.toString());
            }
            System.out.println("Gen2 observed " + host);
            try {
                model.load();
            } catch (RuntimeException error) {
                System.err.println(model.explain());
                System.err.println(model.loadReport());
                throw error;
            }
            try (Session chat = model.newSession()) {
                chat.update(sample);
                chat.start("Say hi", 8, true, 0);
                StringBuilder reply = new StringBuilder();
                int events = 0;
                while (true) {
                    Event event = chat.next();
                    JSONObject data = new JSONObject(event.getJson());
                    if (event.getDone()) {
                        if (!data.has("finish")) throw new AssertionError("No terminal event");
                        break;
                    }
                    reply.append(data.getString("text"));
                    events++;
                }
                JSONObject report = new JSONObject(chat.report());
                if (reply.length() == 0 || report.getInt("text_events") != events ||
                        !report.getString("outcome").matches("Length|Stop")) {
                    throw new AssertionError(report.toString());
                }
                System.out.println("Gen2 device passed " + new JSONObject()
                    .put("thermal", sample.thermal).put("powerSaving", sample.powerSaving)
                    .put("reply", reply).put("report", report));
            }
        }
    }
}
