#import <Foundation/Foundation.h>
#include <TargetConditionals.h>
#if TARGET_OS_OSX
#import <IOKit/ps/IOPowerSources.h>
#import <IOKit/ps/IOPSKeys.h>
#include <sys/sysctl.h>
#endif

void gen2_read_power(int *thermal, int *saving, int *battery, int *pressure) {
    @autoreleasepool {
        NSProcessInfo *info = [NSProcessInfo processInfo];
        if (@available(macOS 10.10.3, iOS 11.0, *)) {
            *thermal = (int)info.thermalState;
        }
        if (@available(macOS 12.0, iOS 9.0, *)) {
            *saving = info.lowPowerModeEnabled ? 1 : 0;
        }
#if TARGET_OS_OSX
        CFTypeRef sources = IOPSCopyPowerSourcesInfo();
        if (sources) {
            CFStringRef source = IOPSGetProvidingPowerSourceType(sources);
            if (source) {
                *battery = CFEqual(source, CFSTR(kIOPSBatteryPowerValue)) ? 1 : 0;
            }
            CFRelease(sources);
        }
        int level = 0;
        size_t size = sizeof(level);
        if (!sysctlbyname("kern.memorystatus_vm_pressure_level", &level, &size, NULL, 0)
            && size == sizeof(level)) {
            *pressure = level;
        }
#endif
    }
}

#if TARGET_OS_OSX
#include <libproc.h>
#include <sys/resource.h>
#include <unistd.h>

// Darwin accounts energy for the whole process. It is a delta counter,
// so collect both snapshots on the same side of the process boundary.
uint64_t gen2_process_energy_nj(void) {
#if defined(RUSAGE_INFO_V6)
    struct rusage_info_v6 info = {0};
    if (proc_pid_rusage(getpid(), RUSAGE_INFO_V6, (rusage_info_t *)&info) == 0)
        return info.ri_energy_nj;
#endif
    return 0;
}
#endif
