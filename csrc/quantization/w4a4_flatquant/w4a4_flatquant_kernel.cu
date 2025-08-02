#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/all.h>
#include <c10/cuda/CUDAGuard.h>
#include <cmath>

#include "../../cuda_compat.h"
#include "../dispatch_utils.h"

namespace vllm {

// 用于int4的量化范围常量
constexpr int INT4_MIN = -8;
constexpr int INT4_MAX = 7;

// CUDA核函数：计算per-token动态量化参数
template<typename scalar_t>
__global__ void compute_dynamic_scale_kernel(
    const scalar_t* __restrict__ input,    // [num_tokens, hidden_size]
    float* __restrict__ scales,            // [num_tokens]
    const float clip_ratio,
    const int hidden_size) {
    
    const int token_idx = blockIdx.x;
    const int tid = threadIdx.x;
    const int stride = blockDim.x;
    
    const scalar_t* token_input = input + token_idx * hidden_size;
    
    // 使用共享内存存储局部最大值
    __shared__ float sdata[256];
    
    float local_max = 0.0f;
    
    // 计算该token的绝对值最大值
    for (int i = tid; i < hidden_size; i += stride) {
        float val = fabsf(static_cast<float>(token_input[i]));
        local_max = fmaxf(local_max, val);
    }
    
    sdata[tid] = local_max;
    __syncthreads();
    
    // 规约求最大值
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] = fmaxf(sdata[tid], sdata[tid + s]);
        }
        __syncthreads();
    }
    
    if (tid == 0) {
        float amax = sdata[0];
        // 应用clip_ratio
        amax = amax * clip_ratio;
        // 计算scale，确保不为零
        float scale = fmaxf(amax / INT4_MAX, 1e-8f);
        scales[token_idx] = scale;
    }
}

// CUDA核函数：Kronecker乘积变换
template<typename scalar_t>
__global__ void kronecker_transform_kernel(
    const scalar_t* __restrict__ input,        // [num_tokens, M * N]
    scalar_t* __restrict__ output,             // [num_tokens, M * N]
    const scalar_t* __restrict__ left_trans,   // [M, M]
    const scalar_t* __restrict__ right_trans,  // [N, N]
    const int num_tokens,
    const int M,
    const int N) {
    
    const int token_idx = blockIdx.x;
    const int m_idx = blockIdx.y;
    const int n_idx = threadIdx.x;
    
    if (token_idx >= num_tokens || m_idx >= M || n_idx >= N) return;
    
    const scalar_t* token_input = input + token_idx * M * N;
    scalar_t* token_output = output + token_idx * M * N;
    
    // 进行 X_new = L^T @ X @ R 的计算
    // 首先计算 X @ R 
    float temp_result = 0.0f;
    for (int k = 0; k < N; k++) {
        temp_result += static_cast<float>(token_input[m_idx * N + k]) * 
                      static_cast<float>(right_trans[k * N + n_idx]);
    }
    
    // 存储中间结果到共享内存
    __shared__ float temp_matrix[32][32]; // 假设M,N <= 32，否则需要调整
    if (m_idx < 32 && n_idx < 32) {
        temp_matrix[m_idx][n_idx] = temp_result;
    }
    __syncthreads();
    
    // 然后计算 L^T @ (X @ R)
    if (m_idx < M && n_idx < N) {
        float final_result = 0.0f;
        for (int k = 0; k < M; k++) {
            if (k < 32 && n_idx < 32) {
                final_result += static_cast<float>(left_trans[k * M + m_idx]) * 
                               temp_matrix[k][n_idx];
            }
        }
        token_output[m_idx * N + n_idx] = static_cast<scalar_t>(final_result);
    }
}

// CUDA核函数：int4量化
template<typename scalar_t>
__global__ void int4_quantize_kernel(
    const scalar_t* __restrict__ input,    // [num_tokens, hidden_size]
    int8_t* __restrict__ output,           // [num_tokens, hidden_size]
    const float* __restrict__ scales,      // [num_tokens]
    const int hidden_size) {
    
    const int token_idx = blockIdx.x;
    const int tid = threadIdx.x;
    const int stride = blockDim.x;
    
    const scalar_t* token_input = input + token_idx * hidden_size;
    int8_t* token_output = output + token_idx * hidden_size;
    const float scale = scales[token_idx];
    const float inv_scale = 1.0f / scale;
    
    for (int i = tid; i < hidden_size; i += stride) {
        float val = static_cast<float>(token_input[i]) * inv_scale;
        int quantized = __float2int_rn(val); // 四舍五入
        // 限制到int4范围
        quantized = max(INT4_MIN, min(INT4_MAX, quantized));
        token_output[i] = static_cast<int8_t>(quantized);
    }
}

// CUDA核函数：int4反量化
template<typename scalar_t>
__global__ void int4_dequantize_kernel(
    const int8_t* __restrict__ input,      // [num_tokens, hidden_size]
    scalar_t* __restrict__ output,         // [num_tokens, hidden_size]
    const float* __restrict__ scales,      // [num_tokens]
    const int hidden_size) {
    
    const int token_idx = blockIdx.x;
    const int tid = threadIdx.x;
    const int stride = blockDim.x;
    
    const int8_t* token_input = input + token_idx * hidden_size;
    scalar_t* token_output = output + token_idx * hidden_size;
    const float scale = scales[token_idx];
    
    for (int i = tid; i < hidden_size; i += stride) {
        float dequantized = static_cast<float>(token_input[i]) * scale;
        token_output[i] = static_cast<scalar_t>(dequantized);
    }
}

// 组合的W4A4 FlatQuant量化核函数
template<typename scalar_t>
__global__ void w4a4_flatquant_combined_kernel(
    const scalar_t* __restrict__ input,        // [num_tokens, M * N]
    int8_t* __restrict__ quantized_output,     // [num_tokens, M * N]
    scalar_t* __restrict__ dequant_output,     // [num_tokens, M * N] (可选)
    float* __restrict__ scales,                // [num_tokens]
    const scalar_t* __restrict__ left_trans,   // [M, M]
    const scalar_t* __restrict__ right_trans,  // [N, N]
    const float clip_ratio,
    const int num_tokens,
    const int M,
    const int N,
    const bool output_dequant) {
    
    const int token_idx = blockIdx.x;
    const int tid = threadIdx.x;
    const int stride = blockDim.x;
    const int hidden_size = M * N;
    
    // 分配共享内存用于中间计算
    extern __shared__ float shmem[];
    float* transformed_data = shmem;
    float* reduction_buffer = shmem + hidden_size;
    
    const scalar_t* token_input = input + token_idx * hidden_size;
    
    // Step 1: Kronecker变换 (简化版本，适用于小规模矩阵)
    for (int idx = tid; idx < hidden_size; idx += stride) {
        int m_idx = idx / N;
        int n_idx = idx % N;
        
        // 计算变换后的值
        float result = 0.0f;
        for (int k = 0; k < N; k++) {
            float temp = 0.0f;
            for (int j = 0; j < M; j++) {
                temp += static_cast<float>(left_trans[j * M + m_idx]) * 
                       static_cast<float>(token_input[j * N + k]);
            }
            result += temp * static_cast<float>(right_trans[k * N + n_idx]);
        }
        transformed_data[idx] = result;
    }
    __syncthreads();
    
    // Step 2: 计算动态scale
    float local_max = 0.0f;
    for (int i = tid; i < hidden_size; i += stride) {
        local_max = fmaxf(local_max, fabsf(transformed_data[i]));
    }
    
    reduction_buffer[tid] = local_max;
    __syncthreads();
    
    // 规约求最大值
    for (int s = stride / 2; s > 0; s >>= 1) {
        if (tid < s && tid + s < stride) {
            reduction_buffer[tid] = fmaxf(reduction_buffer[tid], reduction_buffer[tid + s]);
        }
        __syncthreads();
    }
    
    float scale;
    if (tid == 0) {
        float amax = reduction_buffer[0] * clip_ratio;
        scale = fmaxf(amax / INT4_MAX, 1e-8f);
        scales[token_idx] = scale;
    }
    __syncthreads();
    scale = scales[token_idx];
    
    // Step 3: 量化
    int8_t* token_quantized = quantized_output + token_idx * hidden_size;
    float inv_scale = 1.0f / scale;
    
    for (int i = tid; i < hidden_size; i += stride) {
        float val = transformed_data[i] * inv_scale;
        int quantized = __float2int_rn(val);
        quantized = max(INT4_MIN, min(INT4_MAX, quantized));
        token_quantized[i] = static_cast<int8_t>(quantized);
    }
    
    // Step 4: 可选的反量化
    if (output_dequant) {
        scalar_t* token_dequant = dequant_output + token_idx * hidden_size;
        for (int i = tid; i < hidden_size; i += stride) {
            float dequantized = static_cast<float>(token_quantized[i]) * scale;
            token_dequant[i] = static_cast<scalar_t>(dequantized);
        }
    }
}

} // namespace vllm

// C++ API functions

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> w4a4_flatquant_transform_and_quantize(
    torch::Tensor input,              // [num_tokens, M * N]
    torch::Tensor left_trans,         // [M, M]
    torch::Tensor right_trans,        // [N, N] 
    float clip_ratio,
    bool output_dequant = false) {
    
    TORCH_CHECK(input.is_contiguous());
    TORCH_CHECK(left_trans.is_contiguous());
    TORCH_CHECK(right_trans.is_contiguous());
    TORCH_CHECK(input.is_cuda());
    
    auto options = torch::TensorOptions().dtype(torch::kFloat32).device(input.device());
    
    const int num_tokens = input.size(0);
    const int M = left_trans.size(0);
    const int N = right_trans.size(0);
    const int hidden_size = M * N;
    
    TORCH_CHECK(input.size(1) == hidden_size, "Input hidden size mismatch");
    
    // 创建输出张量
    auto quantized_output = torch::empty({num_tokens, hidden_size}, 
                                       torch::TensorOptions().dtype(torch::kInt8).device(input.device()));
    auto scales = torch::empty({num_tokens}, options);
    
    torch::Tensor dequant_output;
    if (output_dequant) {
        dequant_output = torch::empty_like(input);
    }
    
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    
    // 计算共享内存大小
    size_t shmem_size = (hidden_size + 256) * sizeof(float);
    
    dim3 grid(num_tokens);
    dim3 block(min(256, hidden_size));
    
    VLLM_DISPATCH_FLOATING_TYPES(
        input.scalar_type(), "w4a4_flatquant_combined_kernel", [&] {
            vllm::w4a4_flatquant_combined_kernel<scalar_t><<<grid, block, shmem_size, stream>>>(
                input.data_ptr<scalar_t>(),
                quantized_output.data_ptr<int8_t>(),
                output_dequant ? dequant_output.data_ptr<scalar_t>() : nullptr,
                scales.data_ptr<float>(),
                left_trans.data_ptr<scalar_t>(),
                right_trans.data_ptr<scalar_t>(),
                clip_ratio,
                num_tokens,
                M,
                N,
                output_dequant
            );
        });
    
    if (output_dequant) {
        return std::make_tuple(quantized_output, dequant_output, scales);
    } else {
        return std::make_tuple(quantized_output, torch::Tensor(), scales);
    }
}

// 分离的API函数用于单独步骤

torch::Tensor kronecker_transform(
    torch::Tensor input,              // [num_tokens, M * N]
    torch::Tensor left_trans,         // [M, M]
    torch::Tensor right_trans) {      // [N, N]
    
    TORCH_CHECK(input.is_contiguous());
    TORCH_CHECK(left_trans.is_contiguous()); 
    TORCH_CHECK(right_trans.is_contiguous());
    TORCH_CHECK(input.is_cuda());
    
    const int num_tokens = input.size(0);
    const int M = left_trans.size(0);
    const int N = right_trans.size(0);
    
    auto output = torch::empty_like(input);
    
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    
    dim3 grid(num_tokens, M);
    dim3 block(N);
    
    VLLM_DISPATCH_FLOATING_TYPES(
        input.scalar_type(), "kronecker_transform_kernel", [&] {
            vllm::kronecker_transform_kernel<scalar_t><<<grid, block, 0, stream>>>(
                input.data_ptr<scalar_t>(),
                output.data_ptr<scalar_t>(),
                left_trans.data_ptr<scalar_t>(),
                right_trans.data_ptr<scalar_t>(),
                num_tokens,
                M,
                N
            );
        });
    
    return output;
}

std::tuple<torch::Tensor, torch::Tensor> dynamic_int4_quantize(
    torch::Tensor input,              // [num_tokens, hidden_size]
    float clip_ratio) {
    
    TORCH_CHECK(input.is_contiguous());
    TORCH_CHECK(input.is_cuda());
    
    const int num_tokens = input.size(0);
    const int hidden_size = input.size(1);
    
    auto quantized = torch::empty({num_tokens, hidden_size}, 
                                torch::TensorOptions().dtype(torch::kInt8).device(input.device()));
    auto scales = torch::empty({num_tokens}, 
                             torch::TensorOptions().dtype(torch::kFloat32).device(input.device()));
    
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    
    // 首先计算scales
    dim3 grid1(num_tokens);
    dim3 block1(min(256, hidden_size));
    
    VLLM_DISPATCH_FLOATING_TYPES(
        input.scalar_type(), "compute_dynamic_scale_kernel", [&] {
            vllm::compute_dynamic_scale_kernel<scalar_t><<<grid1, block1, 0, stream>>>(
                input.data_ptr<scalar_t>(),
                scales.data_ptr<float>(),
                clip_ratio,
                hidden_size
            );
        });
    
    // 然后进行量化
    dim3 grid2(num_tokens);
    dim3 block2(min(256, hidden_size));
    
    VLLM_DISPATCH_FLOATING_TYPES(
        input.scalar_type(), "int4_quantize_kernel", [&] {
            vllm::int4_quantize_kernel<scalar_t><<<grid2, block2, 0, stream>>>(
                input.data_ptr<scalar_t>(),
                quantized.data_ptr<int8_t>(),
                scales.data_ptr<float>(),
                hidden_size
            );
        });
    
    return std::make_tuple(quantized, scales);
}

torch::Tensor int4_dequantize(
    torch::Tensor quantized,          // [num_tokens, hidden_size]
    torch::Tensor scales,             // [num_tokens]
    torch::ScalarType target_dtype) {
    
    TORCH_CHECK(quantized.is_contiguous());
    TORCH_CHECK(scales.is_contiguous());
    TORCH_CHECK(quantized.is_cuda());
    
    const int num_tokens = quantized.size(0);
    const int hidden_size = quantized.size(1);
    
    auto output = torch::empty({num_tokens, hidden_size}, 
                             torch::TensorOptions().dtype(target_dtype).device(quantized.device()));
    
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    
    dim3 grid(num_tokens);
    dim3 block(min(256, hidden_size));
    
    VLLM_DISPATCH_FLOATING_TYPES(
        target_dtype, "int4_dequantize_kernel", [&] {
            vllm::int4_dequantize_kernel<scalar_t><<<grid, block, 0, stream>>>(
                quantized.data_ptr<int8_t>(),
                output.data_ptr<scalar_t>(),
                scales.data_ptr<float>(),
                hidden_size
            );
        });
    
    return output;
} 