package ai.gen2;

import android.os.Build;
import android.os.PowerManager;

public final class AndroidSignals {
    private AndroidSignals() {}

    public static Signals read(PowerManager power, int memory, boolean foreground) {
        int status = Build.VERSION.SDK_INT >= 29 ? power.getCurrentThermalStatus() : -1;
        return sample(status, power.isPowerSaveMode(), memory, foreground);
    }

    public static Signals sample(int status, boolean powerSaving, int memory, boolean foreground) {
        Signals signals = new Signals();
        signals.thermal = status < 0 ? 0 : Math.min(3, status) + 1;
        signals.memory = memory;
        signals.powerSaving = powerSaving ? 1 : 0;
        signals.foreground = foreground ? 1 : 0;
        return signals;
    }
}
