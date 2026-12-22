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
