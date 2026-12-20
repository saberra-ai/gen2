unset(GEN2_LAZY_METAL CACHE)
unset(GEN2_MAPPED_VOCAB CACHE)
if(CMAKE_VERSION VERSION_LESS 3.19)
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

function(gen2_apple)
    if(GEN2_MACOS_VOCAB)
        configure_file("${CMAKE_CURRENT_FUNCTION_LIST_DIR}/macos-vocab.h" macos-vocab.h COPYONLY)
        gen2_derive(ggml-base gguf.cpp gen2-gguf.cpp gen2_edit_gguf)
        gen2_derive(llama llama-vocab.cpp gen2-vocab.cpp gen2_edit_vocab)
        set(GEN2_MAPPED_VOCAB ON CACHE INTERNAL "Map large vocabulary tables")
    endif()
    # Non-embedded metallibs can change tensor capabilities during discovery.
    if(TARGET ggml-metal AND GGML_METAL_EMBED_LIBRARY)
        gen2_derive(ggml-metal ggml-metal-device.m gen2-metal-device.m gen2_edit_metal)
        set(GEN2_LAZY_METAL ON CACHE INTERNAL "Compile Metal on first use")
    endif()
endfunction()

cmake_language(DEFER CALL gen2_apple)
