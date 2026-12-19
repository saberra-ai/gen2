package ai.saberra.gen2.text;

import android.app.Activity;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.HandlerThread;
import android.os.PowerManager;
import android.os.SystemClock;
import android.widget.*;
import java.io.File;
import java.nio.charset.StandardCharsets;
import org.json.JSONException;
import org.json.JSONObject;

public final class TextActivity extends Activity {
    private final HandlerThread thread = new HandlerThread("Gen2");
    private Handler worker;
    private PowerManager power;
    private TextView answer, details;
    private Button send;
    private volatile boolean visible;
    private long handle, recoverAt;

    @Override public void onCreate(Bundle state) {
        super.onCreate(state);
        thread.start();
        worker = new Handler(thread.getLooper());
        power = getSystemService(PowerManager.class);
        ScrollView scroll = new ScrollView(this);
        LinearLayout form = new LinearLayout(this);
        form.setOrientation(LinearLayout.VERTICAL);
        int padding = Math.round(20 * getResources().getDisplayMetrics().density);
        form.setPadding(padding, padding * 3, padding, padding * 2);
        TextView title = new TextView(this);
        title.setText("Gen2 Text");
        title.setTextSize(28);
        EditText prompt = new EditText(this);
        prompt.setText("What is a solar eclipse?");
        send = new Button(this);
        send.setText("Send");
        Button cancel = new Button(this);
        cancel.setText("Cancel");
        answer = new TextView(this);
        answer.setTextSize(18);
        details = new TextView(this);
        details.setTextIsSelectable(true);
        form.addView(title);
        form.addView(prompt);
        form.addView(send);
        form.addView(cancel);
        form.addView(answer);
        form.addView(details);
        scroll.addView(form);
        setContentView(scroll);
        send.setOnClickListener(v -> {
            String text = prompt.getText().toString();
            if (text.trim().isEmpty()) return;
            send.setEnabled(false);
            answer.setText("");
            details.setText("Preparing local reply…");
            worker.post(() -> start(text));
        });
        cancel.setOnClickListener(v -> worker.post(() -> {
            if (handle == 0) return;
            try { Native.cancel(handle); }
            catch (IllegalStateException e) { release(e.getMessage()); }
        }));
    }

    private void start(String prompt) {
        try {
            if (!visible || SystemClock.elapsedRealtime() < recoverAt)
                throw new IllegalStateException("Waiting for device recovery");
            if (handle == 0) {
                File model = new File(getExternalFilesDir(null), "model.gguf");
                if (!model.isFile()) throw new IllegalStateException("Install model at " + model);
                handle = Native.open(model.getAbsolutePath().getBytes(StandardCharsets.UTF_8));
                observe(0);
                String plan = Native.read(handle, Native.PLAN);
                runOnUiThread(() -> details.setText(plan));
                try { Native.load(handle); }
                catch (IllegalStateException e) {
                    release(Native.read(handle, Native.LOAD_REPORT));
                    return;
                }
            }
            if (!visible) { release("Interrupted"); return; }
            Native.start(handle, prompt.getBytes(StandardCharsets.UTF_8));
            worker.post(poll);
        } catch (RuntimeException e) { release(e.getMessage()); }
    }

    private final Runnable poll = new Runnable() {
        @Override public void run() {
            try {
                String event = Native.read(handle, Native.POLL);
                if (event == null) { worker.postDelayed(this, 12); return; }
                JSONObject json = new JSONObject(event);
                if (json.has("finish")) {
                    String report = Native.read(handle, Native.REPORT);
                    runOnUiThread(() -> { details.setText(report); send.setEnabled(true); });
                } else {
                    String token = json.getString("text");
                    runOnUiThread(() -> answer.append(token));
                    worker.post(this);
                }
            } catch (JSONException | RuntimeException e) { release(e.getMessage()); }
        }
    };

    private void observe(int pressure) {
        if (handle == 0) return;
        int thermal = 0;
        if (Build.VERSION.SDK_INT >= 29)
            thermal = Math.min(4, power.getCurrentThermalStatus() + 1);
        Native.signals(handle, pressure, thermal, power.isPowerSaveMode(), visible);
    }

    private final Runnable refresh = new Runnable() {
        @Override public void run() {
            if (visible) {
                try { observe(0); }
                catch (IllegalStateException e) { release(e.getMessage()); }
                worker.postDelayed(this, 5000);
            }
        }
    };

    private void interrupt(int pressure, String reason) {
        try { observe(pressure); }
        catch (IllegalStateException e) { reason = e.getMessage(); }
        finally { release(reason); }
    }

    private void release(String reason) {
        worker.removeCallbacks(poll);
        long closing = handle;
        handle = 0;
        if (closing != 0) {
            try { Native.close(closing); }
            catch (IllegalStateException e) { reason += " " + e.getMessage(); }
        }
        String message = reason;
        runOnUiThread(() -> { details.setText(message); send.setEnabled(true); });
    }

    @Override public void onResume() {
        super.onResume();
        visible = true;
        worker.post(refresh);
    }

    @Override public void onPause() {
        visible = false;
        worker.removeCallbacks(refresh);
        worker.post(() -> {
            interrupt(0, "Interrupted. The next turn starts a new session.");
        });
        super.onPause();
    }

    @Override public void onTrimMemory(int level) {
        super.onTrimMemory(level);
        if (worker != null && level != TRIM_MEMORY_UI_HIDDEN) worker.post(() -> {
            recoverAt = SystemClock.elapsedRealtime() + 10000;
            interrupt(3, "Memory warning. Session released.");
        });
    }

    @Override public void onDestroy() {
        thread.quitSafely();
        super.onDestroy();
    }
}
