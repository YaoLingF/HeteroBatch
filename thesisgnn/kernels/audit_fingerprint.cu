// Diagnostic only: deterministic integer fingerprint, not cryptographic proof.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <algorithm>
#include <cstdint>

using T = torch::Tensor;
constexpr int THREADS = 256;

__device__ uint64_t mix(uint64_t z) {
  z ^= z >> 30; z *= 0xbf58476d1ce4e5b9ULL;
  z ^= z >> 27; z *= 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

__device__ void reduce(uint64_t x, uint64_t s, uint64_t* out) {
  __shared__ uint64_t xs[THREADS], ss[THREADS];
  xs[threadIdx.x] = x; ss[threadIdx.x] = s;
  __syncthreads();
  for (int offset = THREADS / 2; offset; offset /= 2) {
    if (threadIdx.x < offset) {
      xs[threadIdx.x] ^= xs[threadIdx.x + offset];
      ss[threadIdx.x] += ss[threadIdx.x + offset];
    }
    __syncthreads();
  }
  if (!threadIdx.x) { out[0] = xs[0]; out[1] = ss[0]; }
}

__global__ void partial(const uint32_t* input, int64_t words, uint64_t* out) {
  uint64_t x = 0, s = 0;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * THREADS + threadIdx.x;
       i < words; i += static_cast<int64_t>(gridDim.x) * THREADS) {
    const uint64_t z = (static_cast<uint64_t>(input[i]) << 32) ^
      (static_cast<uint64_t>(i) * 0x9e3779b97f4a7c15ULL) ^ static_cast<uint64_t>(words);
    x ^= mix(z ^ 0x243f6a8885a308d3ULL);
    s += mix(z ^ 0x13198a2e03707344ULL);
  }
  reduce(x, s, out + static_cast<int64_t>(blockIdx.x) * 2);
}

__global__ void finish(const uint64_t* input, int blocks, uint64_t* out) {
  uint64_t x = 0, s = 0;
  for (int i = threadIdx.x; i < blocks; i += THREADS) {
    x ^= input[static_cast<int64_t>(i) * 2];
    s += input[static_cast<int64_t>(i) * 2 + 1];
  }
  reduce(x, s, out);
}

T fingerprint(T value) {
  TORCH_CHECK(value.is_cuda() && value.is_contiguous(), "Contiguous CUDA tensor required");
  const int64_t bytes = value.numel() * value.element_size();
  TORCH_CHECK(bytes % 4 == 0, "Diagnostic uses complete32-bit words");
  c10::cuda::CUDAGuard guard(value.device());
  const int64_t words = bytes / 4;
  const int blocks = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(2048, (words + 1023) / 1024)));
  auto temporary = torch::empty({blocks, 2}, value.options().dtype(torch::kInt64));
  auto result = torch::empty({2}, value.options().dtype(torch::kInt64));
  const auto stream = c10::cuda::getCurrentCUDAStream();
  partial<<<blocks, THREADS, 0, stream>>>(static_cast<const uint32_t*>(value.data_ptr()), words,
      reinterpret_cast<uint64_t*>(temporary.data_ptr<int64_t>()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  finish<<<1, THREADS, 0, stream>>>(reinterpret_cast<const uint64_t*>(temporary.data_ptr<int64_t>()), blocks,
      reinterpret_cast<uint64_t*>(result.data_ptr<int64_t>()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return result;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("fingerprint", &fingerprint); }
