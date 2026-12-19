#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <vector>
using T = torch::Tensor;

__global__ void normalize(const float* left, const float* right, const int64_t* row,
    const int64_t* col, const int64_t* eid, bool indexed, float slope,
    float* alpha, float* logits, int64_t destinations) {
  const int lane = threadIdx.x % 32;
  const int64_t dst = static_cast<int64_t>(blockIdx.x) * 4 + threadIdx.x / 32;
  if (dst >= destinations) return;
  const int64_t first = row[dst], last = row[dst + 1], degree = last - first;
  float maximum = -INFINITY;
  for (int64_t e = first + lane; e < last; e += 32) {
    const int64_t id = indexed ? eid[e] : e;
    const float value = left[col[e]] + right[dst];
    logits[id] = value;
    maximum = fmaxf(maximum, value > 0 ? value : value * slope);
  }
  for (int offset = 16; offset; offset /= 2)
    maximum = fmaxf(maximum, __shfl_down_sync(0xffffffff, maximum, offset));
  maximum = __shfl_sync(0xffffffff, maximum, 0);
  float local_exp = 0;
  for (int64_t e = first + lane; e < last; e += 32) {
    const int64_t id = indexed ? eid[e] : e;
    const float raw = logits[id];
    local_exp = expf((raw > 0 ? raw : raw * slope) - maximum);
    alpha[id] = local_exp;
  }
  float denominator = 0;
  if (degree <= 32) {
    // Match the CSC edge order of native copy_rhs/sum. Every lane must
    // participate in each shuffle. This is not the warp-tree denominator
    // used by the full fused attention variant.
    for (int i = 0; i < degree; ++i)
      denominator += __shfl_sync(0xffffffff, local_exp, i);
  } else {
    __syncwarp();
    // Correctness fallback for longer rows; training fanouts are <=15.
    // All lanes traverse the same scalar order, avoiding an extra buffer.
    for (int64_t e = first; e < last; ++e)
      denominator += alpha[indexed ? eid[e] : e];
  }
  for (int64_t e = first + lane; e < last; e += 32)
    alpha[indexed ? eid[e] : e] /= denominator;
}

std::vector<T> attention_normalizer_cuda(T left, T right, T row, T col, T eid, double slope) {
  c10::cuda::CUDAGuard guard(left.device());
  auto alpha = torch::empty({col.numel(), 1, 1}, left.options());
  auto logits = torch::empty_like(alpha);
  if (right.size(0)) {
    normalize<<<(right.size(0) + 3) / 4, 128, 0, c10::cuda::getCurrentCUDAStream()>>>(
        left.data_ptr<float>(), right.data_ptr<float>(), row.data_ptr<int64_t>(), col.data_ptr<int64_t>(),
        eid.data_ptr<int64_t>(), eid.numel() != 0, static_cast<float>(slope),
        alpha.data_ptr<float>(), logits.data_ptr<float>(), right.size(0));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {alpha, logits};
}
