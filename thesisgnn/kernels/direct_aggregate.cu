// Adapted from src/hybrid.cu: aggregate immutable input features without a
// full FP32 input matrix. Both sampling locations and both cold routes work.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>

__device__ float read_feature(int64_t local, int64_t f, int64_t width,
    const int64_t* ids, const int32_t* mapping, const int32_t* locations, const int64_t* positions,
    const __half* cached, const __half* cold, const __half* raw, int64_t n_cpu) {
  int64_t id = ids[local]; int32_t slot = locations ? locations[local] : mapping[id];
  if (slot >= 0) return __half2float(cached[int64_t(slot)*width+f]);
  if (n_cpu && positions[local] < n_cpu)
    return __half2float(cold[positions[local]*width+f]);
  return __half2float(raw[id*width+f]);
}

__global__ void direct_kernel(const int64_t* ids, const int32_t* mapping,
    const int32_t* locations, const int64_t* positions, const __half* cached, const __half* cold,
    const __half* raw, int64_t n_cpu, const int64_t* row, const int64_t* col,
    const float* sn, const float* dn, float* aggregate, float* self,
    int64_t nd, int64_t width, bool gcn) {
  int64_t d = (int64_t(blockIdx.x)*blockDim.x+threadIdx.x)/32;
  if (d >= nd) return;
  int lane = threadIdx.x%32;
  for (int64_t f=lane; f<width; f+=32) {
    float sum=0;
    for (int64_t e=row[d]; e<row[d+1]; ++e) {
      int64_t s=col[e];
      float v=read_feature(s,f,width,ids,mapping,locations,positions,cached,cold,raw,n_cpu);
      sum += gcn ? v*sn[s] : v;
    }
    if (gcn) sum *= dn[d];
    else {
      if (row[d+1]>row[d]) sum /= float(row[d+1]-row[d]);
      self[d*width+f]=read_feature(d,f,width,ids,mapping,locations,positions,cached,cold,raw,n_cpu);
    }
    aggregate[d*width+f]=sum;
  }
}

std::vector<torch::Tensor> direct(torch::Tensor ids, torch::Tensor mapping,
    torch::Tensor locations, torch::Tensor positions, torch::Tensor cached, torch::Tensor cold,
    torch::Tensor raw, int64_t n_cpu, torch::Tensor row, torch::Tensor col,
    torch::Tensor sn, torch::Tensor dn, bool gcn) {
  const c10::cuda::CUDAGuard guard(ids.device());
  TORCH_CHECK(ids.is_cuda() && mapping.is_cuda() && mapping.scalar_type()==torch::kInt32,
              "CUDA ids and int32 mapping required");
  TORCH_CHECK(cached.scalar_type()==torch::kFloat16 && raw.scalar_type()==torch::kFloat16 &&
              cold.scalar_type()==torch::kFloat16 && raw.is_pinned(), "pinned FP16 source required");
  TORCH_CHECK(n_cpu>=0 && n_cpu<=cold.size(0), "cold staging bounds");
  int64_t nd=row.numel()-1, width=cached.size(1);
  auto a=torch::empty({nd,width},cached.options().dtype(torch::kFloat32));
  auto s=torch::empty({gcn?0:nd,width},a.options());
  if(nd) {
    direct_kernel<<<(nd*32+127)/128,128,0,c10::cuda::getCurrentCUDAStream()>>>(
      ids.data_ptr<int64_t>(),mapping.data_ptr<int32_t>(),locations.numel()?locations.data_ptr<int32_t>():nullptr,positions.data_ptr<int64_t>(),
      reinterpret_cast<const __half*>(cached.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(cold.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(raw.data_ptr<at::Half>()),n_cpu,
      row.data_ptr<int64_t>(),col.data_ptr<int64_t>(),sn.data_ptr<float>(),dn.data_ptr<float>(),
      a.data_ptr<float>(),s.data_ptr<float>(),nd,width,gcn);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {a,s};
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("direct",&direct);}
