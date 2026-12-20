#import "gen2-metal-device.m"

@interface TestCompiler : NSObject
@property(nonatomic, assign) id<MTLDevice> sourceDevice;
@end

@implementation TestCompiler
- (id<MTLLibrary>)newLibraryWithData:(dispatch_data_t)data error:(NSError **)error {
    if (error) *error = [NSError errorWithDomain:@"test" code:1 userInfo:nil];
    return nil;
}

- (id<MTLLibrary>)newLibraryWithSource:(NSString *)source
                              options:(MTLCompileOptions *)options
                                error:(NSError **)error {
    return [self.sourceDevice newLibraryWithSource:source options:options error:error];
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
        TestCompiler *compiler = [TestCompiler new];
        dev->mtl_device = (id<MTLDevice>)compiler;
        assert(ggml_metal_device_get_library(dev) == NULL);
        assert(dev->library == NULL);
        compiler.sourceDevice = real;
        ggml_metal_library_t fallback = ggml_metal_library_init_uncached(dev);
        assert(fallback && !fallback->single_library);
        ggml_metal_library_free(fallback);
        [compiler release];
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
        const char *expected = getenv("GEN2_TEST_METAL_LIBRARY");
        if (expected) {
            assert(strcmp(expected, dev->library->single_library ? "precompiled" : "source") == 0);
        }
        ggml_metal_device_free(dev);
    }
    puts("Metal startup, retry, concurrent reuse and shutdown passed");
    return 0;
}
