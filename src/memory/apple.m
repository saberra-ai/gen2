#import <Metal/Metal.h>
#include <mach/mach.h>
#include <malloc/malloc.h>

uint64_t gen2_available_memory(void) {
    mach_port_t host = mach_host_self();
    vm_statistics64_data_t vm = {0};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    kern_return_t result = host_statistics64(host, HOST_VM_INFO64, (host_info64_t)&vm, &count);
    mach_port_deallocate(mach_task_self(), host);
    if (result != KERN_SUCCESS || count < HOST_VM_INFO64_COUNT) return UINT64_MAX;
    // Free pages include speculative pages. Count reclaimable inactive pages once.
    return ((uint64_t)vm.free_count + vm.inactive_count) * vm_page_size;
}

void gen2_read_memory(uint64_t *rss, uint64_t *footprint, uint64_t *device,
                      uint64_t *heap_used, uint64_t *heap_allocated) {
    task_vm_info_data_t info = {0};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &count) == KERN_SUCCESS
        && count >= TASK_VM_INFO_REV1_COUNT) {
        *rss = info.resident_size;
        *footprint = info.phys_footprint;
    }
    malloc_statistics_t stats = {0};
    malloc_zone_statistics(NULL, &stats);
    *heap_used = stats.size_in_use;
    *heap_allocated = stats.size_allocated;
    @autoreleasepool {
        id<MTLDevice> gpu = MTLCreateSystemDefaultDevice();
        if (@available(macOS 10.13, iOS 11.0, *)) {
            if (gpu) *device = gpu.currentAllocatedSize;
        }
        [gpu release];
    }
}
