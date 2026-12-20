unset(GEN2_METAL_CHECKPOINTS CACHE)
unset(GEN2_LAZY_METAL CACHE)
unset(GEN2_MAPPED_VOCAB CACHE)
if(CMAKE_VERSION VERSION_LESS 3.19)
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
    if(NOT target STREQUAL "ggml-metal")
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
        add_custom_command(OUTPUT "${obj}"
            COMMAND xcrun -sdk macosx metal -O3 -std=metal3.1 -mtargetos=macosx14.0
                    -DGGML_METAL_HAS_BF16=1 -I "${dir}" -I "${dir}/.."
                    -c "${dir}/${kernel}" -o "${obj}"
            DEPENDS "${dir}/${kernel}" ${headers} "${dir}/../ggml-common.h" "${dir}/ggml-metal-impl.h"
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

macro(gen2_edit_metal)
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

macro(gen2_edit_vocab)
    gen2_replace("std::vector<token_data>" "gen2_vocab::table<token_data>")
    gen2_replace("std::vector<std::string> cache" "gen2_vocab::table<std::string> cache")
endmacro()

macro(gen2_edit_metal_registry)
    gen2_replace([=[    if (strcmp(name, "ggml_backend_get_features") == 0) {]=]
                 [=[    if (strcmp(name, "ggml_backend_set_abort_callback") == 0) {
        return (void *)ggml_backend_metal_set_abort_callback;
    }
    if (strcmp(name, "ggml_backend_get_features") == 0) {]=])
endmacro()

macro(gen2_edit_metal_graph)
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
    if(GEN2_MACOS_VOCAB)
        configure_file("${CMAKE_CURRENT_FUNCTION_LIST_DIR}/macos-vocab.h" macos-vocab.h COPYONLY)
        gen2_derive(ggml-base gguf.cpp gen2-gguf.cpp gen2_edit_gguf)
        gen2_derive(llama llama-vocab.cpp gen2-vocab.cpp gen2_edit_vocab)
        set(GEN2_MAPPED_VOCAB ON CACHE INTERNAL "Map large vocabulary tables")
    endif()
    # Non-embedded metallibs can change tensor capabilities during discovery.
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
