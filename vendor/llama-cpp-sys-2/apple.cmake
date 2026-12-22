unset(GEN2_METAL_CHECKPOINTS CACHE)
unset(GEN2_LAZY_METAL CACHE)
unset(GEN2_MAPPED_VOCAB CACHE)
unset(GEN2_FIXED_REPACK CACHE)
unset(GEN2_ARM_BATCH_PARITY CACHE)
if(CMAKE_VERSION VERSION_LESS 3.19)
    if(GEN2_METAL_SHORT_PREFILL)
        message(FATAL_ERROR "Metal short prefill requires CMake 3.19 or newer")
    endif()
    if(GEN2_PRECOMPILE_METAL)
        message(FATAL_ERROR "Precompiling Metal requires CMake 3.19 or newer")
    endif()
    message(WARNING "CMake 3.19+ enables deferred Metal and macOS vocabulary mappings. Using upstream sources.")
    return()
endif()

function(gen2_replace before after)
    string(REPLACE "${before}" "${after}" result "${content}")
    if(result STREQUAL content)
        message(FATAL_ERROR "Gen2 source mismatch. Check the pinned ${original} for ${before}")
    endif()
    set(content "${result}" PARENT_SCOPE)
endfunction()

function(gen2_derive target filename output edit)
    get_target_property(dir ${target} SOURCE_DIR)
    get_target_property(sources ${target} SOURCES)
    set(original "${dir}/${filename}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${original}")
    file(READ "${original}" content)
    cmake_language(CALL ${edit})
    if(target STREQUAL "ggml-base" OR target STREQUAL "llama")
        set(content "#include \"macos-vocab.h\"\n${content}")
    else()
        target_include_directories(${target} PRIVATE "${dir}")
    endif()
    set(derived "${CMAKE_CURRENT_BINARY_DIR}/${output}")
    file(CONFIGURE OUTPUT "${derived}" CONTENT "@content@" @ONLY)
    # llama excludes core sources from the model unity build by file name.
    set_source_files_properties("${derived}" TARGET_DIRECTORY ${target}
                                PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)
    list(FIND sources "${filename}" index)
    if(index EQUAL -1)
        message(FATAL_ERROR "Gen2 expected ${filename} in ${target}")
    endif()
    list(REMOVE_AT sources ${index})
    list(INSERT sources ${index} "${derived}")
    set_property(TARGET ${target} PROPERTY SOURCES "${sources}")
endfunction()

function(gen2_precompile_metal)
    get_target_property(dir ggml-metal SOURCE_DIR)
    get_directory_property(kernels DIRECTORY "${dir}" DEFINITION METALLIB_KERNEL_SOURCES)
    if(NOT kernels)
        message(FATAL_ERROR "Missing ggml-metal kernel list")
    endif()
    set(out "${CMAKE_CURRENT_BINARY_DIR}/gen2-metal")
    file(MAKE_DIRECTORY "${out}")
    file(GLOB headers CONFIGURE_DEPENDS "${dir}/kernels/*.h" "${dir}/kernels/*_common.metal")
    set(objects "")
    foreach(kernel IN LISTS kernels)
        get_filename_component(name "${kernel}" NAME_WE)
        set(obj "${out}/${name}.air")
        set(source "${dir}/${kernel}")
        if(GEN2_METAL_SHORT_PREFILL AND kernel STREQUAL "kernels/mul_mm.metal")
            set(source "${out}/mul_mm.metal")
            file(CONFIGURE OUTPUT "${source}" CONTENT [=[#include "kernels/mul_mm.metal"
@short_prefill_source@
]=] @ONLY)
        endif()
        add_custom_command(OUTPUT "${obj}"
            COMMAND xcrun -sdk macosx metal -O3 -std=metal3.1 -mtargetos=macosx14.0
                    -DGGML_METAL_HAS_BF16=1 -I "${dir}" -I "${dir}/.."
                    -c "${source}" -o "${obj}"
            DEPENDS "${source}" "${dir}/${kernel}" ${headers} "${dir}/../ggml-common.h" "${dir}/ggml-metal-impl.h"
            VERBATIM)
        list(APPEND objects "${obj}")
    endforeach()
    set(lib "${out}/gen2.metallib")
    add_custom_command(OUTPUT "${lib}"
        COMMAND xcrun -sdk macosx metallib ${objects} -o "${lib}"
        DEPENDS ${objects} VERBATIM)
    add_custom_target(gen2-metallib DEPENDS "${lib}")
    add_dependencies(ggml-metal gen2-metallib)
    set(asm "${out}/gen2-metallib.s")
    file(CONFIGURE OUTPUT "${asm}" CONTENT [=[
.section __TEXT,__gen2_metal,regular
.p2align 4
.globl _gen2_metallib_start
_gen2_metallib_start:
.incbin "@lib@"
.globl _gen2_metallib_end
_gen2_metallib_end:
]=] @ONLY)
    set_source_files_properties("${asm}" TARGET_DIRECTORY ggml-metal PROPERTIES OBJECT_DEPENDS "${lib}")
    target_sources(ggml-metal PRIVATE "${asm}")
endfunction()

macro(gen2_edit_short_prefill)
    gen2_replace([=[    snprintf(base, 256, "kernel_mul_mm_%s_%s", ggml_type_name(tsrc0), ggml_type_name(tsrc1));]=]
                 [=[    const ggml_tensor * a = op->src[0];
    const ggml_tensor * b = op->src[1];
    const auto dense_matrix = [](const ggml_tensor * t) {
        // Both shared and private Metal buffer bases are 16-byte aligned.
        // A view's data pointer already incorporates its byte offset.
        return t->ne[2] == 1 && t->ne[3] == 1 && t->data &&
               reinterpret_cast<uintptr_t>(t->data) % 16 == 0 &&
               t->nb[0] == ggml_type_size(t->type) &&
               !ggml_is_transposed(t) && ggml_is_contiguous(t);
    };
    constexpr int max_output_rows = INT32_MAX / 48;
    if (!has_tensor && (tsrc0 == GGML_TYPE_Q4_K || tsrc0 == GGML_TYPE_Q6_K) &&
            tsrc1 == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
            a->ne[0] > 0 && a->ne[0] <= INT32_MAX && a->ne[0] % 256 == 0 &&
            op->ne[0] > 0 && op->ne[0] <= max_output_rows && op->ne[0] % 64 == 0 &&
            op->ne[1] >= 33 && op->ne[1] <= 48 &&
            a->ne[0] == b->ne[0] && a->ne[1] == op->ne[0] && b->ne[1] == op->ne[1] &&
            dense_matrix(a) && dense_matrix(b) && dense_matrix(op)) {
        snprintf(base, 256, "kernel_mul_mm_gen2_%s_f32", ggml_type_name(tsrc0));
        auto tile = ggml_metal_library_get_pipeline(lib, base);
        if (!tile.pipeline) {
            tile = ggml_metal_library_compile_pipeline(lib, base, base, nullptr);
        }
        if (tile.pipeline) {
            static_assert(N_MM_SIMD_GROUP_X * N_MM_SIMD_GROUP_Y == 4, "Expected four SIMD groups");
            static_assert(sizeof(ggml_fp16_t) == 2, "Expected two-byte Metal half");
            tile.nr0 = 32;
            tile.nr1 = 48;
            tile.nsg = N_MM_SIMD_GROUP_X * N_MM_SIMD_GROUP_Y;
            tile.smem = (32 + 48) * 64 * sizeof(ggml_fp16_t);
            return tile;
        }
    }

    snprintf(base, 256, "kernel_mul_mm_%s_%s", ggml_type_name(tsrc0), ggml_type_name(tsrc1));]=])
endmacro()

macro(gen2_edit_metal)
    if(GEN2_METAL_SHORT_PREFILL)
        string(REPLACE "\\" "\\\\" escaped "${short_prefill_source}")
        string(REPLACE "\"" "\\\"" escaped "${escaped}")
        string(REPLACE "\n" "\\n" escaped "${escaped}")
        set(compile "                lib = [device newLibraryWithSource:src options:options error:&error];")
        set(append [=[                if (kind == GGML_METAL_LIB_MUL_MM) {
                    NSString * combined = [src stringByAppendingString:@"\n@escaped@"];
                    lib = [device newLibraryWithSource:combined options:options error:&error];
                } else {
    @compile@
                }]=])
        string(CONFIGURE "${append}" append @ONLY)
        gen2_replace("${compile}" "${append}")
    endif()
    gen2_replace("    ggml_metal_library_t library;" "    _Atomic(ggml_metal_library_t) library;")
    gen2_replace([=[    ggml_metal_device_t dev = calloc(1, sizeof(struct ggml_metal_device));

    assert(dev != NULL);]=] [=[    ggml_metal_device_t dev = calloc(1, sizeof(struct ggml_metal_device));

    assert(dev != NULL);
    atomic_init(&dev->library, NULL);]=])
    gen2_replace([=[                dev->library = ggml_metal_library_init(dev);
                if (!dev->library) {
                    GGML_LOG_ERROR("%s: error: failed to create library\n", __func__);
                }

]=] "")

    # The context retries via library_init on failure. Publish that result too,
    # so operations and device teardown always see the same library.
    gen2_replace("ggml_metal_library_t ggml_metal_library_init("
                 "static ggml_metal_library_t ggml_metal_library_init_uncached(")
    gen2_replace([=[    return dev->library;]=] [=[    ggml_metal_library_t lib = atomic_load_explicit(&dev->library, memory_order_acquire);
    if (!lib && dev->mtl_device) {
        @synchronized (dev->mtl_device) {
            lib = atomic_load_explicit(&dev->library, memory_order_acquire);
            if (!lib) {
                lib = ggml_metal_library_init_uncached(dev);
                atomic_store_explicit(&dev->library, lib, memory_order_release);
            }
        }
    }
    return lib;
}

ggml_metal_library_t ggml_metal_library_init(ggml_metal_device_t dev) {
    return ggml_metal_device_get_library(dev);]=])
    if(CMAKE_SYSTEM_NAME STREQUAL "Darwin")
        file(READ "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/native-revision" native_revision)
        string(SHA256 archive_revision "${native_revision}-${GEN2_PRECOMPILE_METAL}-${GEN2_METAL_SHORT_PREFILL}")
        string(SUBSTRING "${archive_revision}" 0 16 archive_revision)
        configure_file("${CMAKE_CURRENT_FUNCTION_LIST_DIR}/metal-archive.h" metal-archive.h @ONLY)
        gen2_replace([=[    NSLock * lock;
};]=] [=[    NSLock * lock;
    id<MTLBinaryArchive> archive;
    NSURL * archive_url;
    bool archive_dirty;
    bool trace;
};

#include "metal-archive.h"]=])
        gen2_replace([=[                lib = ggml_metal_library_init_uncached(dev);]=]
                     [=[                bool trace = gen2_metal_flag("GEN2_METAL_TRACE");
                int64_t start = trace ? ggml_time_us() : 0;
                lib = ggml_metal_library_init_uncached(dev);
                if (lib) {
                    lib->trace = trace;
                    if (trace) fprintf(stderr, "GEN2_METAL library %s %lld us\n",
                            lib->single_library ? "precompiled" : "source", ggml_time_us() - start);
                    gen2_archive_open(lib);
                }]=])
        gen2_replace("    ggml_metal_pipelines_free(lib->pipelines);"
                     [=[    gen2_metal_archive_save(lib);
    [lib->archive release];
    [lib->archive_url release];
    ggml_metal_pipelines_free(lib->pipelines);]=])
        gen2_replace("[device newComputePipelineStateWithFunction:mtl_function error:&error]"
                     "gen2_metal_pipeline(lib, device, mtl_function, &error)")
    endif()
    if(GEN2_PRECOMPILE_METAL)
        gen2_replace([=[    // shared MTLCompileOptions preprocessor macros (matches the build-time defines)]=] [=[
    if (@available(macOS 14.0, *)) {
        if (ggml_metal_device_get_props(dev)->has_bfloat && !ggml_metal_device_get_props(dev)->has_tensor) {
            extern const char gen2_metallib_start[], gen2_metallib_end[];
            dispatch_data_t data = dispatch_data_create(gen2_metallib_start,
                    gen2_metallib_end - gen2_metallib_start, NULL, ^{});
            NSError * error = nil;
            res->objs[0] = [device newLibraryWithData:data error:&error];
            dispatch_release(data);
            if (res->objs[0]) {
                res->single_library = true;
                GGML_LOG_INFO("%s: using embedded metal library (precompiled)\n", __func__);
                return res;
            }
            GGML_LOG_WARN("%s: precompiled Metal unavailable, compiling source: %s\n",
                          __func__, [[error description] UTF8String]);
        }
    }
]=])
    endif()
endmacro()

macro(gen2_edit_gguf)
    gen2_replace("std::vector<std::string>" "gen2_vocab::table<std::string>")
    gen2_replace("const gen2_vocab::table<std::string> & value)" "gen2_vocab::table<std::string> value)")
    gen2_replace("data_string = value;" "data_string = std::move(value);")
    gen2_replace("template <typename T>\n    bool read(std::vector<T> & dst,"
                 "template <typename T, typename A>\n    bool read(std::vector<T, A> & dst,")
    gen2_replace("std::vector<T> value;" "gen2_vocab::input<T> value;")
    gen2_replace("kv.emplace_back(key, value);\n    } else {" "kv.emplace_back(key, std::move(value));\n    } else {")
    gen2_replace("ctx->kv.emplace_back(key, tmp);" "ctx->kv.emplace_back(key, std::move(tmp));")
endmacro()

macro(gen2_edit_prefetch)
    gen2_replace([=[#include "llama-model-loader.h"]=] [=[#include "llama-model-loader.h"
#include <charconv>
#include <cstdlib>]=])
    gen2_replace("        mappings.reserve(files.size());" [=[        int layers = -1;
        if (prefetch && use_mmap) {
            if (const char * value = std::getenv("GEN2_PREFETCH_LAYERS")) {
                const char * end = value + std::strlen(value);
                auto count = std::from_chars(value, end, layers);
                if (count.ec != std::errc{} || count.ptr != end || layers < 0) {
                    layers = -1;
                }
            }
        }
        mappings.reserve(files.size());]=])
    gen2_replace("const size_t prefetch_size = prefetch && use_mmap ? -1 : 0;"
                 "const size_t prefetch_size = layers < 0 && prefetch && use_mmap ? -1 : 0;")
    gen2_replace("            mmaps_used.emplace_back(mapping->size(), 0);" [=[            if (layers >= 0 && !is_numa) {
                llama_memory_ranges ranges;
                if (layers > 0) {
                    for (const auto & [name, w] : weights_map) {
                        if (w.idx != idx || name.compare(0, 4, "blk.") != 0) continue;
                        int layer = -1;
                        const char * end = name.data() + name.size();
                        auto part = std::from_chars(name.data() + 4, end, layer);
                        if (part.ec != std::errc{} || part.ptr == end || *part.ptr != '.' ||
                                layer < 0 || layer >= layers || lazy.has(w.tensor)) continue;
                        ranges.push_back({static_cast<const char *>(mapping->addr()) + w.offs, ggml_nbytes(w.tensor)});
                    }
                }
                if (const char * trace = std::getenv("GEN2_METAL_TRACE"); trace && strcmp(trace, "1") == 0) {
                    fprintf(stderr, "GEN2_METAL prefetch file=%u layers=%d tensors=%zu\n", idx, layers, ranges.size());
                }
                llama_prefetch(std::move(ranges));
            }
            mmaps_used.emplace_back(mapping->size(), 0);]=])
endmacro()

macro(gen2_edit_graph_reuse)
    # A rejected graph is reset before use. Only the diagnostic pass needs
    # to enumerate the remaining incompatible inputs.
    gen2_replace("        const bool cur = input->can_reuse(params);" [=[        const bool cur = input->can_reuse(params);
        if (!cur && debug == 0) {
            return false;
        }]=])
endmacro()

macro(gen2_edit_vocab)
    gen2_replace("std::vector<token_data>" "gen2_vocab::table<token_data>")
    gen2_replace("std::vector<std::string> cache" "gen2_vocab::table<std::string> cache")
    gen2_replace("\n    std::unordered_map<std::string, llama_token> token_to_id;"
                 "\n    gen2_vocab::index_storage indexes;\n    gen2_vocab::index<std::string, llama_token> token_to_id{indexes};")
    gen2_replace("std::unordered_map<bpe_rank_key, int, pair_hash> bpe_ranks;"
                 "gen2_vocab::index<bpe_rank_key, int, pair_hash> bpe_ranks{indexes};")
endmacro()

# Each caller specifies 4 or 8 bytes. Inline both calls so Clang can
# lower the tiny copies to loads and stores throughout the tensor loop.
macro(gen2_edit_repack)
    foreach(k IN ITEMS 4 6)
        foreach(signature IN ITEMS "int repack_q${k}_K_to_q${k}_K_8_bl" "block_q${k}_Kx8 make_block_q${k}_Kx8")
            gen2_replace("static ${signature}(" "static inline __attribute__((always_inline)) ${signature}(")
        endforeach()
    endforeach()
endmacro()

macro(gen2_edit_arm_repack)
    gen2_replace([=[#include "../../repack.h"]=] [=[#include "ggml-cpu/repack.h"]=])

    # Round each Q6_K 8x4 and 8x8 superblock product before accumulation, as GEMV does.
    gen2_replace([=[                    acc_f32[idx0] = vmlaq_f32(acc_f32[idx0], vcvtq_f32_s32(acc_0123), sbd_scale_0123[row]);
                    acc_f32[idx1] = vmlaq_f32(acc_f32[idx1], vcvtq_f32_s32(acc_4567), sbd_scale_4567[row]);]=]
                 [=[                    const float32x4_t w_0123 = vmulq_f32(vcvtq_f32_s32(acc_0123), sbd_scale_0123[row]);
                    const float32x4_t w_4567 = vmulq_f32(vcvtq_f32_s32(acc_4567), sbd_scale_4567[row]);
                    acc_f32[idx0] = vaddq_f32(acc_f32[idx0], w_0123);
                    acc_f32[idx1] = vaddq_f32(acc_f32[idx1], w_4567);]=])
    gen2_replace([=[                        const float32x4_t scale = vmulq_f32(q6_d, q8_d);

                        acc_f32[2 * i + j] =
                            vmlaq_f32(acc_f32[2 * i + j], vcvtq_f32_s32(reorder_acc[2 * i + j]), scale);]=]
                 [=[                        const float32x4_t scale = vmulq_f32(q6_d, q8_d);

                        const float32x4_t product = vmulq_f32(vcvtq_f32_s32(reorder_acc[2 * i + j]), scale);
                        acc_f32[2 * i + j] = vaddq_f32(acc_f32[2 * i + j], product);]=])

    # Match Q4_K 8x8 GEMM by accumulating integer dots and applying the scale once, after bias.
    gen2_replace([=[            float32x4_t sb_min_1   = vmulq_f32(q4_dmin_1, q8_d);

            // interleaved bias_acc: [0]->r0 0123, [1]->r0 4567]=]
                 [=[            float32x4_t sb_min_1   = vmulq_f32(q4_dmin_1, q8_d);

            // interleaved bias_acc: [0]->r0 0123, [1]->r0 4567
            int32x4_t dot[2] = { vdupq_n_s32(0), vdupq_n_s32(0) };]=])
    gen2_replace([=[                    int16x4_t   group_scales_hi = p == 0 ? vget_low_s16(q4sb_scales[1]) : vget_high_s16(q4sb_scales[1]);
                    float32x4_t sb_scale        = p == 0 ? sb_scale_0 : sb_scale_1;

                    // 0123 or 4567
                    float32x4_t sumf_0 =
                        vcvtq_f32_s32(vmulq_s32(vmovl_s16(group_scales_lo), vpaddq_s32(acc_lo[p], acc_lo[p + 1])));
                    acc_f32[i] = vfmaq_f32(acc_f32[i], sb_scale, sumf_0);

                    float32x4_t sumf_1 =
                        vcvtq_f32_s32(vmulq_s32(vmovl_s16(group_scales_hi), vpaddq_s32(acc_hi[p], acc_hi[p + 1])));
                    acc_f32[i] = vfmaq_f32(acc_f32[i], sb_scale, sumf_1);]=]
                 [=[                    int16x4_t   group_scales_hi = p == 0 ? vget_low_s16(q4sb_scales[1]) : vget_high_s16(q4sb_scales[1]);
                    dot[i] = vmlaq_s32(dot[i], vmovl_s16(group_scales_lo), vpaddq_s32(acc_lo[p], acc_lo[p + 1]));
                    dot[i] = vmlaq_s32(dot[i], vmovl_s16(group_scales_hi), vpaddq_s32(acc_hi[p], acc_hi[p + 1]));]=])
    gen2_replace([=[            acc_f32[1] = vmlsq_f32(acc_f32[1], vcvtq_f32_s32(bias_acc[1]), sb_min_1);]=]
                 [=[            acc_f32[1] = vmlsq_f32(acc_f32[1], vcvtq_f32_s32(bias_acc[1]), sb_min_1);
            acc_f32[0] = vmlaq_f32(acc_f32[0], vcvtq_f32_s32(dot[0]), sb_scale_0);
            acc_f32[1] = vmlaq_f32(acc_f32[1], vcvtq_f32_s32(dot[1]), sb_scale_1);]=])
endmacro()

macro(gen2_edit_metal_registry)
    gen2_replace([=[    if (strcmp(name, "ggml_backend_get_features") == 0) {]=]
                 [=[    if (strcmp(name, "ggml_backend_set_abort_callback") == 0) {
        return (void *)ggml_backend_metal_set_abort_callback;
    }
    if (strcmp(name, "ggml_backend_get_features") == 0) {]=])
endmacro()

macro(gen2_edit_metal_graph)
    gen2_replace("void ggml_metal_free(ggml_metal_t ctx) {"
                 [=[extern void gen2_metal_archive_save(ggml_metal_library_t lib);

void ggml_metal_free(ggml_metal_t ctx) {
    gen2_metal_archive_save(ctx->lib);]=])
    gen2_replace("enum ggml_status ggml_metal_graph_compute("
                 "static enum ggml_status gen2_metal_submit(")
    string(APPEND content [=[

enum ggml_status ggml_metal_graph_compute(ggml_metal_t ctx, struct ggml_cgraph * gf) {
    if (!ctx->abort_callback) {
        return gen2_metal_submit(ctx, gf);
    }

    const int max_nodes = 96;
    for (int start = 0; start < gf->n_nodes; ) {
        if (ctx->abort_callback(ctx->abort_callback_data)) {
            return GGML_STATUS_ABORTED;
        }
        const int end = start + MIN(max_nodes, gf->n_nodes - start);
        struct ggml_cgraph view = ggml_graph_view(gf, start, end);
        enum ggml_status status = gen2_metal_submit(ctx, &view);
        ggml_metal_synchronize(ctx);
        ctx->gf = NULL;
        if (status != GGML_STATUS_SUCCESS) {
            return status;
        }
        if (ctx->has_error) {
            return GGML_STATUS_FAILED;
        }
        start = end;
    }
    return GGML_STATUS_SUCCESS;
}
]=])
endmacro()

function(gen2_apple)
    if(CMAKE_SYSTEM_NAME STREQUAL "Darwin" AND CMAKE_CXX_COMPILER_ID MATCHES "Clang"
       AND TARGET ggml-cpu AND GGML_CPU_REPACK)
        gen2_derive(ggml-cpu ggml-cpu/repack.cpp gen2-repack.cpp gen2_edit_repack)
        set(GEN2_FIXED_REPACK ON CACHE INTERNAL "Specialize Q4_K and Q6_K interleave widths")
        get_target_property(cpu_sources ggml-cpu SOURCES)
        if("ggml-cpu/arch/arm/repack.cpp" IN_LIST cpu_sources)
            gen2_derive(ggml-cpu ggml-cpu/arch/arm/repack.cpp gen2-arm-repack.cpp gen2_edit_arm_repack)
            set(GEN2_ARM_BATCH_PARITY ON CACHE INTERNAL "Match ARM Q4_K and Q6_K GEMM and GEMV rounding")
        endif()
    endif()
    if(GEN2_MACOS_VOCAB)
        configure_file("${CMAKE_CURRENT_FUNCTION_LIST_DIR}/macos-vocab.h" macos-vocab.h COPYONLY)
        gen2_derive(ggml-base gguf.cpp gen2-gguf.cpp gen2_edit_gguf)
        gen2_derive(llama llama-vocab.cpp gen2-vocab.cpp gen2_edit_vocab)
        gen2_derive(llama llama-model-loader.cpp gen2-model-loader.cpp gen2_edit_prefetch)
        gen2_derive(llama llama-graph.cpp gen2-graph.cpp gen2_edit_graph_reuse)
        set(GEN2_MAPPED_VOCAB ON CACHE INTERNAL "Map large vocabulary tables")
    endif()
    if(GEN2_METAL_SHORT_PREFILL)
        if(NOT TARGET ggml-metal OR NOT GGML_METAL_EMBED_LIBRARY OR NOT CMAKE_SYSTEM_NAME STREQUAL "Darwin")
            message(FATAL_ERROR "Short prefill requires an embedded macOS Metal build")
        endif()
        get_target_property(metal_dir ggml-metal SOURCE_DIR)
        get_directory_property(kernels DIRECTORY "${metal_dir}" DEFINITION METALLIB_KERNEL_SOURCES)
        if(NOT "kernels/mul_mm.metal" IN_LIST kernels)
            message(FATAL_ERROR "Missing ggml-metal mul_mm kernel")
        endif()
        set(shader "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/short-prefill.metal")
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${shader}")
        file(READ "${shader}" short_prefill_source)
        gen2_derive(ggml-metal ggml-metal-device.cpp gen2-metal-device.cpp gen2_edit_short_prefill)
    endif()
    # Non-embedded metallibs can change tensor capabilities during discovery.
    # Probe the actual compiler. Xcode can install xcrun shims without
    # installing the Metal toolchain. Keep explicit requests strict.
    if(GEN2_METAL_AUTO AND TARGET ggml-metal AND GGML_METAL_EMBED_LIBRARY
       AND CMAKE_SYSTEM_NAME STREQUAL "Darwin")
        execute_process(COMMAND xcrun -sdk macosx metal -std=metal3.1 -mtargetos=macosx14.0
                        -fsyntax-only -x metal /dev/null
                        RESULT_VARIABLE compiler OUTPUT_QUIET ERROR_QUIET TIMEOUT 15)
        execute_process(COMMAND xcrun -sdk macosx --find metallib
                        RESULT_VARIABLE linker OUTPUT_QUIET ERROR_QUIET TIMEOUT 15)
        if(compiler STREQUAL "0" AND linker STREQUAL "0")
            set(GEN2_PRECOMPILE_METAL ON CACHE BOOL "Embed precompiled Metal shaders" FORCE)
        else()
            message(STATUS "Metal tools unavailable, embedding Metal source only")
        endif()
    endif()
    if(GEN2_PRECOMPILE_METAL)
        if(NOT TARGET ggml-metal OR NOT GGML_METAL_EMBED_LIBRARY OR NOT CMAKE_SYSTEM_NAME STREQUAL "Darwin")
            message(FATAL_ERROR "Precompiled Metal requires an embedded macOS Metal build")
        endif()
        gen2_precompile_metal()
    endif()
    if(TARGET ggml-metal AND GGML_METAL_EMBED_LIBRARY)
        if(CMAKE_SYSTEM_NAME STREQUAL "Darwin")
            gen2_derive(ggml-metal ggml-metal.cpp gen2-metal.cpp gen2_edit_metal_registry)
            gen2_derive(ggml-metal ggml-metal-context.m gen2-metal-context.m gen2_edit_metal_graph)
            set(GEN2_METAL_CHECKPOINTS ON CACHE INTERNAL "Poll cancellation between Metal graph views")
        endif()
        gen2_derive(ggml-metal ggml-metal-device.m gen2-metal-device.m gen2_edit_metal)
        set(GEN2_LAZY_METAL ON CACHE INTERNAL "Compile Metal on first use")
    endif()
endfunction()

cmake_language(DEFER CALL gen2_apple)
