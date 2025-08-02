#pragma once

#include <torch/all.h>

// W4A4 FlatQuant 量化相关函数声明

// 组合函数：Kronecker变换 + 动态量化
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> w4a4_flatquant_transform_and_quantize(
    torch::Tensor input,              // [num_tokens, M * N]
    torch::Tensor left_trans,         // [M, M]
    torch::Tensor right_trans,        // [N, N] 
    float clip_ratio,
    bool output_dequant = false);

// 单独的Kronecker变换
torch::Tensor kronecker_transform(
    torch::Tensor input,              // [num_tokens, M * N]
    torch::Tensor left_trans,         // [M, M]
    torch::Tensor right_trans);       // [N, N]

// 动态int4量化
std::tuple<torch::Tensor, torch::Tensor> dynamic_int4_quantize(
    torch::Tensor input,              // [num_tokens, hidden_size]
    float clip_ratio);

// int4反量化
torch::Tensor int4_dequantize(
    torch::Tensor quantized,          // [num_tokens, hidden_size]
    torch::Tensor scales,             // [num_tokens]
    torch::ScalarType target_dtype); 