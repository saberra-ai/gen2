// Included after ggml_metal_library in the generated macOS backend.
// The library lock protects the archive, just like the in-memory pipelines.
#include <sys/stat.h>
#include <unistd.h>

static bool gen2_metal_flag(const char * name) {
    const char * flag = getenv(name);
    return flag && strcmp(flag, "1") == 0;
}

static void gen2_archive_open(ggml_metal_library_t lib) {
    const char * dir = getenv("GEN2_METAL_CACHE_DIR");
    if (!dir || dir[0] != '/') return;
    struct stat st;
    if (lstat(dir, &st) || !S_ISDIR(st.st_mode) || st.st_uid != geteuid() || (st.st_mode & 0077)) return;

    if (@available(macOS 11.0, *)) {
        @autoreleasepool {
            id<MTLDevice> device = ggml_metal_device_get_obj(lib->dev);
            const struct ggml_metal_device_props * props = ggml_metal_device_get_props(lib->dev);
            NSOperatingSystemVersion os = NSProcessInfo.processInfo.operatingSystemVersion;
            NSString * key = [NSString stringWithFormat:@"gen2-@archive_revision@-%llx-%ld.%ld.%ld-%d%d%d.metalar",
                    device.registryID, (long)os.majorVersion, (long)os.minorVersion, (long)os.patchVersion,
                    props->has_bfloat, props->has_tensor, lib->single_library];
            NSURL * root = [NSURL fileURLWithFileSystemRepresentation:dir isDirectory:YES relativeToURL:nil];
            NSURL * url = [root URLByAppendingPathComponent:key];
            bool prepare = gen2_metal_flag("GEN2_METAL_PREPARE");
            bool exists = !lstat(url.fileSystemRepresentation, &st);
            if (exists && (!S_ISREG(st.st_mode) || st.st_uid != geteuid())) return;
            if (!prepare && !exists) return;

            MTLBinaryArchiveDescriptor * descriptor = [MTLBinaryArchiveDescriptor new];
            if (exists) descriptor.url = url;
            NSError * error = nil;
            lib->archive = [device newBinaryArchiveWithDescriptor:descriptor error:&error];
            if (!lib->archive && exists && prepare) {
                descriptor.url = nil;
                lib->archive = [device newBinaryArchiveWithDescriptor:descriptor error:&error];
            }
            [descriptor release];
            if (lib->archive && prepare) lib->archive_url = [url retain];
            if (lib->trace) fprintf(stderr, "GEN2_METAL archive %s\n",
                    !lib->archive ? "unavailable" : prepare ? "capture" : "read");
        }
    }
}

void gen2_metal_archive_save(ggml_metal_library_t lib);

void gen2_metal_archive_save(ggml_metal_library_t lib) {
    if (!lib || !lib->archive_url) return;
    if (@available(macOS 11.0, *)) {
        [lib->lock lock];
        if (lib->archive_dirty) {
            @autoreleasepool {
                NSURL * path = lib->archive_url;
                NSURL * temp = [path.URLByDeletingLastPathComponent URLByAppendingPathComponent:NSUUID.UUID.UUIDString];
                NSError * error = nil;
                if ([lib->archive serializeToURL:temp error:&error] &&
                        !rename(temp.fileSystemRepresentation, path.fileSystemRepresentation)) {
                    lib->archive_dirty = false;
                    if (lib->trace) fprintf(stderr, "GEN2_METAL saved %s\n", path.lastPathComponent.UTF8String);
                } else {
                    unlink(temp.fileSystemRepresentation);
                    if (lib->trace) fprintf(stderr, "GEN2_METAL archive save failed\n");
                }
            }
        }
        [lib->lock unlock];
    }
}

static id<MTLComputePipelineState> gen2_metal_pipeline(ggml_metal_library_t lib, id<MTLDevice> device,
        id<MTLFunction> function, NSError ** error) {
    int64_t start = lib->trace ? ggml_time_us() : 0;
    id<MTLComputePipelineState> pipeline = nil;
    if (@available(macOS 11.0, *)) {
        if (lib->archive) {
            MTLComputePipelineDescriptor * desc = [MTLComputePipelineDescriptor new];
            desc.computeFunction = function;
            NSError * archive_error = nil;
            if (lib->archive_url) {
                if ([lib->archive addComputePipelineFunctionsWithDescriptor:desc error:&archive_error]) {
                    lib->archive_dirty = true;
                }
            } else {
                desc.binaryArchives = @[lib->archive];
                pipeline = [device newComputePipelineStateWithDescriptor:desc
                        options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:&archive_error];
            }
            [desc release];
        }
    }
    bool hit = pipeline != nil;
    if (!pipeline) pipeline = [device newComputePipelineStateWithFunction:function error:error];
    if (lib->trace) fprintf(stderr, "GEN2_METAL pipeline %s %s %lld us\n",
            hit ? "hit" : "compile", function.name.UTF8String, ggml_time_us() - start);
    return pipeline;
}
