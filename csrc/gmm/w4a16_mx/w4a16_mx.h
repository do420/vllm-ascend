// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include "../../aclnn_torch_adapter/op_api_common.h"

namespace vllm_ascend::w4a16_mx {
// PyTorch stores two E2M1 elements per byte. ACLNN expects the logical
// [E,K,N] dimensions and a C0 of 16 elements for BF16 activations.
struct PackedWeight {
    const at::Tensor& data;
};

inline aclTensorList* ConvertType(const PackedWeight& weight)
{
    static const auto create = GET_OP_API_FUNC(aclCreateTensor);
    static const auto list = GET_OP_API_FUNC(aclCreateTensorList);
    TORCH_CHECK(create && list, "ACL tensor descriptors are unavailable");
    const auto& w = weight.data;
    const int64_t e = w.size(0), n = w.size(1) * 16, k = w.size(2) * 16;
    const std::array<int64_t, 3> shape{e, k, n}, strides{k * n, n, 1};
    const std::array<int64_t, 5> storage{e, n / 16, k / 16, 16, 16};
    auto* tensor = create(shape.data(), 3, ACL_FLOAT4_E2M1, strides.data(), 0, ACL_FORMAT_FRACTAL_NZ_C0_16,
                          storage.data(), 5, const_cast<void*>(w.const_data_ptr()));
    TORCH_CHECK(tensor, "Invalid MXFP4 weight descriptor");
    const aclTensor* entry = tensor;
    auto* result = list(&entry, 1);
    if (!result) {
        Release(tensor);
        TORCH_CHECK(false, "Failed to create MXFP4 weight list");
    }
    return result;
}

inline at::Tensor gmm(const at::Tensor& x, const at::Tensor& w, const at::Tensor& scale, const at::Tensor& ends)
{
    TORCH_CHECK(x.is_privateuseone() && x.dim() == 2 && x.scalar_type() == at::kBFloat16, "Expected BF16 NPU matrix");
    for (const auto& t : {x, w, scale, ends}) {
        TORCH_CHECK(t.device() == x.device() && t.is_contiguous() && IsOpInputBaseFormat(t),
                    "Inputs must be dense, contiguous and on the same device");
    }
    TORCH_CHECK(w.dim() == 5 && w.scalar_type() == at::kByte && w.size(3) == 16 && w.size(4) == 8,
                "Expected packed [E,N/16,K/16,16,8] weight");
    const int64_t e = w.size(0), n = w.size(1) * 16, k = x.size(1);
    TORCH_CHECK(e > 0 && n > 0 && k > 0 && k % 32 == 0 && w.size(2) == k / 16, "Invalid MXFP4 dimensions");
    TORCH_CHECK(scale.scalar_type() == at::ScalarType::Float8_e8m0fnu && scale.sizes() == at::IntArrayRef({e, k / 32, n}),
                "Expected [E,K/32,N] E8M0 scales");
    TORCH_CHECK(ends.scalar_type() == at::kLong && ends.dim() == 1 && ends.size(0) == e, "Invalid group list");
    const c10_npu::OptionalNPUGuard guard(x.device());
    auto y = at::empty({x.size(0), n}, x.options());
    if (!x.size(0)) {
        return y;
    }
    const at::TensorList inputs(x), scales(scale), outputs(y);
    const PackedWeight weights{w};
    std::nullptr_t nil = nullptr;
    const int64_t split = 3, zero = 0;
    EXEC_NPU_CMD(aclnnGroupedMatmulWeightNz, inputs, weights, nil, nil, nil, scales, nil, nil, ends,
                 nil, nil, nil, split, zero, zero, zero, nil, zero, outputs, nil, nil);
    return y;
}
}  // namespace vllm_ascend::w4a16_mx
