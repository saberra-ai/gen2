unset(GEN2_LAZY_METAL CACHE)
if(CMAKE_VERSION VERSION_LESS 3.19)
    message(WARNING "CMake 3.19+ enables lazy Metal initialization. Using upstream initialization.")
    return()
endif()

function(gen2_replace before after)
    string(REPLACE "${before}" "${after}" result "${device}")
    if(result STREQUAL device)
        message(FATAL_ERROR "Gen2 Metal source mismatch. Check the pinned ggml-metal-device.m")
    endif()
    set(device "${result}" PARENT_SCOPE)
endfunction()

function(gen2_lazy_metal)
    # Non-embedded metallibs can change tensor capabilities during discovery.
    if(NOT TARGET ggml-metal OR NOT GGML_METAL_EMBED_LIBRARY)
        return()
    endif()

    get_target_property(dir ggml-metal SOURCE_DIR)
    get_target_property(sources ggml-metal SOURCES)
    set(original "${dir}/ggml-metal-device.m")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${original}")
    file(READ "${original}" device)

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

    set(derived "${CMAKE_CURRENT_BINARY_DIR}/gen2-metal-device.m")
    file(CONFIGURE OUTPUT "${derived}" CONTENT "@device@" @ONLY)
    list(FIND sources ggml-metal-device.m index)
    if(index EQUAL -1)
        message(FATAL_ERROR "Gen2 expected ggml-metal-device.m in ggml-metal")
    endif()
    list(REMOVE_AT sources ${index})
    list(INSERT sources ${index} "${derived}")
    set_property(TARGET ggml-metal PROPERTY SOURCES "${sources}")
    target_include_directories(ggml-metal PRIVATE "${dir}")
    set(GEN2_LAZY_METAL ON CACHE INTERNAL "Compile Metal on first use")
endfunction()

cmake_language(DEFER CALL gen2_lazy_metal)
