#import "gen2-metal-device.m"

@interface UnavailableCompiler : NSObject
@end

@implementation UnavailableCompiler
- (id<MTLLibrary>)newLibraryWithSource:(NSString *)source
                              options:(MTLCompileOptions *)options
                                error:(NSError **)error {
    return nil;
}
@end

int main(void) {
    @autoreleasepool {
        ggml_metal_device_t unused = ggml_metal_device_init(0, 1);
        assert(unused && unused->mtl_device && !unused->library);
        ggml_metal_device_free(unused);

        ggml_metal_device_t dev = ggml_metal_device_init(0, 1);
        assert(dev && dev->mtl_device && !dev->library);
        id<MTLDevice> real = dev->mtl_device;
        dev->mtl_device = (id<MTLDevice>)[UnavailableCompiler new];
        assert(ggml_metal_device_get_library(dev) == NULL);
        assert(dev->library == NULL);
        [dev->mtl_device release];
        dev->mtl_device = real;

        enum { workers = 16 };
        ggml_metal_library_t results[workers] = { NULL };
        ggml_metal_library_t *slots = results;
        dispatch_apply(workers, DISPATCH_APPLY_AUTO, ^(size_t i) {
            @autoreleasepool {
                slots[i] = i % 2 ? ggml_metal_device_get_library(dev) : ggml_metal_library_init(dev);
            }
        });
        assert(dev->library && ggml_metal_library_get_device(dev->library) == dev);
        for (size_t i = 0; i < workers; ++i) {
            assert(results[i] == dev->library);
        }
        ggml_metal_device_free(dev);
    }
    puts("Metal startup, retry, concurrent reuse and shutdown passed");
    return 0;
}
