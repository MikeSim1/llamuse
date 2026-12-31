#include "muse-38l-math.cuh"

#include "ggml-cuda.h"

#include "mmq-few.cuh"
#include "mm.cuh"
#include "mmvq.cuh"

#include <algorithm>
#include <climits>
#include <cmath>
#include <vector>

namespace muse38l {

bool math_supported(ggml_type type, int batch) {
    if (batch < 1 || batch > 512) {
        return false;
    }
    switch (type) {
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_XS:
            return true;
        default:
            return false;
    }
}

bool math_compatible(const ggml_tensor & weight, int batch) {
    if (!math_supported(weight.type, batch) || weight.ne[0] <= 0 || weight.ne[0] > INT_MAX - 512 ||
        weight.ne[0] % 256 != 0 || weight.ne[1] <= 0 || weight.ne[1] > INT_MAX || weight.ne[1] % 16 != 0 ||
        weight.ne[2] != 1 || weight.ne[3] != 1 || weight.op != GGML_OP_NONE || weight.extra || weight.view_src ||
        !weight.data ||
        !weight.buffer || ggml_backend_buffer_get_usage(weight.buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        return false;
    }
    const auto block_bytes = ggml_type_size(weight.type);
    const auto alignment = std::min(size_t(16), block_bytes & (~block_bytes + 1));
    return reinterpret_cast<uintptr_t>(weight.data) % alignment == 0 && weight.nb[0] == block_bytes && weight.nb[1] % block_bytes == 0 &&
           weight.nb[1] >= ggml_row_size(weight.type, weight.ne[0]) &&
           weight.nb[1] / block_bytes <= INT_MAX / weight.ne[1];
}

namespace {

ggml_tensor dense_f32(float * data, int64_t rows, int columns) {
    ggml_tensor tensor = {};
    tensor.type = GGML_TYPE_F32;
    tensor.data = data;
    tensor.ne[0] = rows;
    tensor.ne[1] = columns;
    tensor.ne[2] = tensor.ne[3] = 1;
    tensor.nb[0] = sizeof(float);
    tensor.nb[1] = rows * sizeof(float);
    tensor.nb[2] = tensor.nb[3] = columns * tensor.nb[1];
    return tensor;
}

void dispatch(ggml_backend_cuda_context & ctx, const ggml_tensor & weight, const float * input, float * output, int batch) {
    auto x = dense_f32(const_cast<float *>(input), weight.ne[0], batch);
    auto y = dense_f32(output, weight.ne[1], batch);
    y.op = GGML_OP_MUL_MAT;
    y.src[0] = const_cast<ggml_tensor *>(&weight);
    y.src[1] = &x;
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    // The unaligned few-row cp.async stage can read through the last logical byte.
    // Shards promise only their exact byte range, so require exact 16-byte copies.
    if (ggml_row_size(weight.type, 256) % 16 == 0 && ggml_cuda_is_aligned(&weight, 16) &&
        ggml_cuda_should_use_mmq_few(&weight, &x, nullptr, &y, cc)) {
        ggml_cuda_mul_mat_q_few(ctx, &weight, &x, nullptr, &y, nullptr);
    } else if (batch <= MMVQ_MAX_BATCH_SIZE) {
        ggml_cuda_mul_mat_vec_q(ctx, &weight, &x, nullptr, &y, nullptr);
    } else {
        ggml_cuda_mul_mat_q(ctx, &weight, &x, nullptr, &y);
    }
}

__global__ void swiglu_kernel(float * gate, const float * up, int count) {
    const int index = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (index < count) {
        const float x = gate[index];
        gate[index] = (x / (1.0f + expf(-x))) * up[index];
    }
}

} // namespace

void matmul(ggml_backend_cuda_context & ctx, const ggml_tensor & weight,
            const float * input, float * output, int batch) {
    GGML_ASSERT(math_compatible(weight, batch) && input && output && input != output);
    ggml_cuda_set_device(ctx.device);
    GGML_ASSERT(ggml_cuda_info().devices[ctx.device].cc == GGML_CUDA_CC_AMPERE_GA10X);
    // IQ1_M has no full MMQ kernel. Its small-batch kernels still read strided shards directly.
    const int tile = weight.type == GGML_TYPE_IQ1_M ? MMVQ_MAX_BATCH_SIZE : batch;
    for (int first = 0; first < batch; first += tile) {
        dispatch(ctx, weight, input + first * weight.ne[0], output + first * weight.ne[1], std::min(tile, batch - first));
    }
}

void swiglu(cudaStream_t stream, float * gate, const float * up, int count) {
    GGML_ASSERT(gate && up && gate != up && count > 0);
    constexpr int threads = 256;
    swiglu_kernel<<<1 + (count - 1) / threads, threads, 0, stream>>>(gate, up, count);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace muse38l

namespace {

struct fixture_buffer {
    ggml_backend_buffer_t handle;

    ~fixture_buffer() {
        if (handle) {
            ggml_backend_buffer_free(handle);
        }
    }
};

bool check_matmul(int device) {
    ggml_cuda_set_device(device);
    ggml_backend_cuda_context ctx(device);
    constexpr int full_inner = 1024;
    constexpr int max_inner = 768;
    constexpr int rows = 48;
    constexpr int maximum_batch = 512;

    std::vector<float> weights(full_inner * rows);
    std::vector<float> inputs(max_inner * maximum_batch);
    std::vector<float> actual(rows * maximum_batch);
    std::vector<float> decoded(full_inner * rows);
    const std::vector<float> importance(full_inner, 1.0f);
    for (size_t i = 0; i < weights.size(); ++i) {
        weights[i] = 0.60f * std::sin(0.051f * float(i)) + 0.21f * std::cos(0.191f * float(i + 1));
    }
    for (size_t i = 0; i < inputs.size(); ++i) {
        inputs[i] = 0.51f * std::cos(0.0304f * float(i)) + 0.37f * std::sin(0.8225f * float(i + 3));
    }
    const auto buft = ggml_backend_cuda_buffer_type(device);
    fixture_buffer input{ggml_backend_buft_alloc_buffer(buft, inputs.size() * sizeof(float))};
    fixture_buffer output{ggml_backend_buft_alloc_buffer(buft, actual.size() * sizeof(float))};
    if (!input.handle || !output.handle) {
        return false;
    }
    auto * x = static_cast<float *>(ggml_backend_buffer_get_base(input.handle));
    auto * y = static_cast<float *>(ggml_backend_buffer_get_base(output.handle));
    CUDA_CHECK(cudaMemcpy(x, inputs.data(), inputs.size() * sizeof(float), cudaMemcpyHostToDevice));

    const int batches[] = {1, 8, 16, 33, 512};
    const ggml_type formats[] = {
        GGML_TYPE_Q2_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_Q8_0,
        GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K,
        GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS,
        GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_XS,
    };
    for (const auto type : formats) {
        struct layout {
            int inner;
            int actual_inner;
            int skip;
        };
        const layout layouts[] = {
            {512, 512, 0}, {512, 768, 0}, {512, 768, 256}, {256, 768, 512}, {768, 1024, 256},
        };
        for (const auto & [inner, actual_inner, skip] : layouts) {
            const size_t stride = ggml_row_size(type, actual_inner);
            const size_t byte_offset = skip ? ggml_row_size(type, skip) : 0;
            std::vector<uint8_t> packed(stride * rows);
            if (ggml_quantize_chunk(type, weights.data(), packed.data(), 0, rows, actual_inner, importance.data()) != packed.size()) {
                return false;
            }
            fixture_buffer storage{ggml_backend_buft_alloc_buffer(buft, packed.size())};
            if (!storage.handle) {
                return false;
            }
            ggml_backend_buffer_set_usage(storage.handle, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            auto * data = static_cast<char *>(ggml_backend_buffer_get_base(storage.handle));
            CUDA_CHECK(cudaMemcpy(data, packed.data(), packed.size(), cudaMemcpyHostToDevice));
            ggml_tensor w = {};
            w.type = type;
            w.data = data + byte_offset;
            w.buffer = storage.handle;
            w.ne[0] = inner;
            w.ne[1] = rows;
            w.ne[2] = w.ne[3] = 1;
            w.nb[0] = ggml_type_size(type);
            w.nb[1] = stride;
            w.nb[2] = w.nb[3] = stride * rows;
            for (int row = 0; row < rows; ++row) {
                ggml_get_type_traits(type)->to_float(packed.data() + row * stride, decoded.data() + row * actual_inner, actual_inner);
            }
            for (const int batch : batches) {
                muse38l::matmul(ctx, w, x, y, batch);
                CUDA_CHECK(cudaMemcpyAsync(actual.data(), y, batch * rows * sizeof(float),
                                           cudaMemcpyDeviceToHost, ctx.stream()));
                CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
                double err2 = 0.0;
                double ref2 = 0.0;
                for (int column = 0; column < batch; ++column) {
                    for (int row = 0; row < rows; ++row) {
                        const float * source = inputs.data() + column * inner;
                        const float * weight = decoded.data() + row * actual_inner + skip;
                        double ref = 0.0;
                        for (int k = 0; k < inner; ++k) {
                            ref += double(source[k]) * weight[k];
                        }
                        const double err = actual[column * rows + row] - ref;
                        err2 += err * err;
                        ref2 += ref * ref;
                    }
                }
                const double relative_error = std::sqrt(err2 / ref2);
                // MMQ and MMVQ quantize the input activations to Q8.
                if (!std::isfinite(relative_error) || relative_error > 0.028) {
                    GGML_LOG_ERROR("38l shard fixture failed for %s, batch %d, stride %zu, relative error %.6f\n",
                                   ggml_type_name(type), batch, stride, relative_error);
                    return false;
                }
            }
        }
    }

    muse38l::swiglu(ctx.stream(), x, y, int(actual.size()));
    std::vector<float> glu(actual.size());
    CUDA_CHECK(cudaMemcpyAsync(glu.data(), x, glu.size() * sizeof(float), cudaMemcpyDeviceToHost, ctx.stream()));
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    for (size_t i = 0; i < glu.size(); ++i) {
        const float expected = actual[i] * (inputs[i] / (1.0f + std::exp(-inputs[i])));
        if (!std::isfinite(glu[i]) || std::abs(glu[i] - expected) > 2.e-6f * (1.0f + std::abs(expected))) {
            return false;
        }
    }
    return true;
}

} // namespace

extern "C" {
GGML_BACKEND_API int muse_38l_math_self_test_v1(int device) {
    if (device < 0 || device >= ggml_backend_cuda_get_device_count() ||
        ggml_cuda_info().devices[device].cc != GGML_CUDA_CC_AMPERE_GA10X) {
        return 2;
    }
    return check_matmul(device) ? 0 : 1;
}
}
