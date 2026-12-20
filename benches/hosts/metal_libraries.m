#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <time.h>

static uint64_t now(void) {
    return clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
}

static NSSet *compile(id<MTLDevice> device, NSArray<NSString *> *sources, uint64_t *us) {
    NSMutableSet *names = [NSMutableSet set];
    uint64_t start = now();
    dispatch_apply(sources.count, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
        @autoreleasepool {
            MTLCompileOptions *options = [MTLCompileOptions new];
            options.preprocessorMacros = @{@"GGML_METAL_HAS_BF16": @"1", @"GGML_METAL_EMBED_LIBRARY": @"1"};
            NSError *error = nil;
            id<MTLLibrary> library = [device newLibraryWithSource:sources[i] options:options error:&error];
            if (!library) {
                NSLog(@"%@", error);
                exit(1);
            }
            @synchronized (names) {
                [names addObjectsFromArray:library.functionNames];
            }
        }
    });
    *us = (now() - start) / 1000;
    return names;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc < 3) {
            fprintf(stderr, "usage: metal-libraries gen2.metallib source1.metal ...\n");
            return 1;
        }
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        NSString *tag = [NSUUID UUID].UUIDString;
        NSMutableArray *sources = [NSMutableArray array];
        for (int i = 2; i < argc; ++i) {
            NSString *source = [NSString stringWithContentsOfFile:@(argv[i])
                                                        encoding:NSUTF8StringEncoding error:NULL];
            if (!source) return 1;
            [sources addObject:[source stringByAppendingFormat:@"\n// %@\n", tag]];
        }
        NSData *data = [NSData dataWithContentsOfFile:@(argv[1])];
        if (!device || !data.length) return 1;
        dispatch_data_t bytes = dispatch_data_create(data.bytes, data.length, NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        NSError *error = nil;
        uint64_t start = now();
        id<MTLLibrary> lib = [device newLibraryWithData:bytes error:&error];
        uint64_t loaded = (now() - start) / 1000;
        if (!lib) {
            NSLog(@"%@", error);
            return 1;
        }
        NSSet *expected = [NSSet setWithArray:lib.functionNames];
        uint64_t first, repeat;
        if (!expected.count || ![expected isEqualToSet:compile(device, sources, &first)]
                            || ![expected isEqualToSet:compile(device, sources, &repeat)]) {
            fprintf(stderr, "kernel names differ\n");
            return 1;
        }
        printf("{\"sources\":%d,\"functions\":%lu,\"library_us\":%llu,\"source_us\":%llu,\"repeat_us\":%llu}\n",
               argc - 2, (unsigned long)expected.count, loaded, first, repeat);
    }
    return 0;
}
