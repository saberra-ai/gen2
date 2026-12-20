#ifndef GGML_METAL_HAS_TENSOR
template<typename Q, void (*unpack)(device const Q *, short, thread half4x4 &)>
kernel void gen2_mul(
        constant ggml_metal_kargs_mul_mm & args,
        device const char * src0,
        device const char * src1,
        device      float * dst,
        threadgroup  half * sm [[threadgroup(0)]],
        uint3 grid [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int rows = 32;
    constexpr int columns = 48;
    constexpr int depth = 64;
    const int row = rows * grid.y;
    threadgroup half * a = sm;
    threadgroup half * b = sm + depth * rows;
    simdgroup_float8x8 c[6];
    for (short i = 0; i < 6; ++i) {
        c[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }

    device const Q * w = (device const Q *)(src0 + args.nb01 * (row + tid / 4));
    for (int k = 0; k < args.ne00; k += depth) {
        half4x4 tmp;
        unpack(w + k / 256, (k / 16) % 16 + tid % 4, tmp);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        *(threadgroup half4x4 *)(a + 16 * tid) = tmp;

        for (short j = tid; j < columns * (depth / 8); j += 128) {
            const int input_col = min(int(j / 8), int(args.ne1) - 1);
            device const float2x4 * q = (device const float2x4 *)(src1 + args.nb11 * input_col);
            *(threadgroup half2x4 *)(b + 8 * j) = half2x4(q[k / 8 + j % 8]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        FOR_UNROLL (short p = 0; p < depth; p += 8) {
            simdgroup_half8x8 ma[2], mb[3];
            FOR_UNROLL (short i = 0; i < 2; ++i) {
                simdgroup_load(ma[i], a + (16 * (sg % 2) + i * 8) * depth + p, depth, 0, true);
            }
            FOR_UNROLL (short i = 0; i < 3; ++i) {
                simdgroup_load(mb[i], b + (24 * (sg / 2) + i * 8) * depth + p, depth, 0, false);
            }
            FOR_UNROLL (short i = 0; i < 6; ++i) {
                simdgroup_multiply_accumulate(c[i], mb[i / 2], ma[i % 2], c[i]);
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float * tail = (threadgroup float *)sm;
    for (short i = 0; i < 6; ++i) {
        const int x = 16 * (sg % 2) + 8 * (i % 2);
        const int y = 24 * (sg / 2) + 8 * (i / 2);
        if (y + 8 <= args.ne1) {
            simdgroup_store(c[i], dst + row + x + y * args.ne0, args.ne0, 0, false);
        } else if (y < args.ne1) {
            simdgroup_store(c[i], tail + x, rows, 0, false);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int j = tid; j < 8 * (args.ne1 % 8); j += 128) {
        const int col = args.ne1 / 8 * 8 + j / 8;
        *(device float4 *)(dst + row + 4 * (j % 8) + col * args.ne0) = ((threadgroup float4 *)tail)[j];
    }
}

typedef decltype(gen2_mul<block_q4_K, dequantize_q4_K>) gen2_mul_t;
template [[host_name("kernel_mul_mm_gen2_q4_K_f32")]] kernel gen2_mul_t gen2_mul<block_q4_K, dequantize_q4_K>;
template [[host_name("kernel_mul_mm_gen2_q6_K_f32")]] kernel gen2_mul_t gen2_mul<block_q6_K, dequantize_q6_K>;
#endif
