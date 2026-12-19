#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <vector>

using T = torch::Tensor;

__device__ float warp_sum(float value) {
  for (int offset = 16; offset > 0; offset /= 2)
    value += __shfl_down_sync(0xffffffff, value, offset);
  return __shfl_sync(0xffffffff, value, 0);
}

__global__ void forward_kernel(const float* features, const float* left, const float* right,
    const int64_t* row, const int64_t* col, const int64_t* eids, bool explicit_eids,
    float* output, float* alpha, float* logits, int64_t destinations, int width, float slope) {
  const int lane = threadIdx.x % 32;
  const int64_t dst = static_cast<int64_t>(blockIdx.x) * 4 + threadIdx.x / 32;
  if (dst >= destinations) return;  // complete warp exits together
  const int64_t start = row[dst], end = row[dst + 1];
  float maximum = -INFINITY;
  for (int64_t edge = start + lane; edge < end; edge += 32) {
    const int64_t eid = explicit_eids ? eids[edge] : edge;
    const float raw = left[col[edge]] + right[dst];
    logits[eid] = raw;
    const float score = raw > 0 ? raw : raw * slope;
    maximum = fmaxf(maximum, score);
  }
  for (int offset = 16; offset > 0; offset /= 2)
    maximum = fmaxf(maximum, __shfl_down_sync(0xffffffff, maximum, offset));
  maximum = __shfl_sync(0xffffffff, maximum, 0);
  float denominator = 0;
  for (int64_t edge = start + lane; edge < end; edge += 32) {
    const int64_t eid = explicit_eids ? eids[edge] : edge;
    const float raw = logits[eid];
    const float score = raw > 0 ? raw : raw * slope;
    const float value = expf(score - maximum);
    alpha[eid] = value;
    denominator += value;
  }
  denominator = warp_sum(denominator);
  for (int64_t edge = start + lane; edge < end; edge += 32) {
    const int64_t eid = explicit_eids ? eids[edge] : edge;
    alpha[eid] /= denominator;
  }
  __syncwarp();
  for (int feature = lane; feature < width; feature += 32) {
    float value = 0;
    for (int64_t edge = start; edge < end; ++edge) {
      const int64_t eid = explicit_eids ? eids[edge] : edge;
      value += alpha[eid] * features[col[edge] * width + feature];
    }
    output[dst * width + feature] = value;
  }
}

std::vector<T> fused_order_forward_cuda(T f, T l, T r, T row, T col, T eid, double slope) {
  c10::cuda::CUDAGuard guard(f.device());
  auto output = torch::empty({r.size(0), 1, f.size(2)}, f.options());
  auto alpha = torch::empty({col.numel(), 1, 1}, f.options());
  auto logits = torch::empty_like(alpha);
  if (r.size(0)) {
    forward_kernel<<<(r.size(0) + 3) / 4, 128, 0, c10::cuda::getCurrentCUDAStream()>>>(
        f.data_ptr<float>(), l.data_ptr<float>(), r.data_ptr<float>(),
        row.data_ptr<int64_t>(), col.data_ptr<int64_t>(), eid.data_ptr<int64_t>(),
        eid.numel() != 0, output.data_ptr<float>(), alpha.data_ptr<float>(),
        logits.data_ptr<float>(), r.size(0), f.size(2), static_cast<float>(slope));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {output, alpha, logits};
}
