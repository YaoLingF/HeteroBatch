#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>

// One warp owns one input row. Cache hits and UVA misses write directly into
// the final FP32 input matrix. CPU-owned cold rows are filled by scatter later.
__global__ void fetch_kernel(const int64_t* ids, const int32_t* map,
    const __half* raw, const __half* cached, const int64_t* plan,
    int64_t n_cpu, float* out, int64_t n, int64_t width) {
  const int64_t i = int64_t(blockIdx.x)*4 + threadIdx.x/32;
  if (i>=n || (plan && plan[i]>=0 && plan[i]<n_cpu)) return;
  const auto id=ids[i]; const auto slot=map[id];
  const __half* source = slot>=0 ? cached+int64_t(slot)*width : raw+id*width;
  for (int64_t j=threadIdx.x%32; j<width; j+=32) out[i*width+j]=__half2float(source[j]);
}

__global__ void fetch_async_kernel(const int64_t* ids, const int32_t* map,
    const __half* raw, const __half* cached, const int64_t* plan,
    float* out, int64_t n, int64_t width, const int64_t* total, double fraction) {
  const int64_t i=int64_t(blockIdx.x)*4+threadIdx.x/32;
  const int64_t n_cpu=int64_t(floor(double(*total)*fraction+.5));
  if (i>=n || (plan[i]>=0 && plan[i]<n_cpu))return;
  const auto id=ids[i];const auto slot=map[id];
  const __half* source=slot>=0?cached+int64_t(slot)*width:raw+id*width;
  for (int64_t j=threadIdx.x%32;j<width;j+=32)out[i*width+j]=__half2float(source[j]);
}

__global__ void compact_async_kernel(const int64_t* ids, const int64_t* plan,
    const int64_t* total, double fraction, int64_t* out, int64_t n) {
  const int64_t i=int64_t(blockIdx.x)*256+threadIdx.x;
  const int64_t count=int64_t(floor(double(*total)*fraction+.5));
  if (i==0)out[0]=count;
  if (i<n && plan[i]>=0 && plan[i]<count)out[plan[i]+1]=ids[i];
}

__global__ void scatter_kernel(const int64_t* plan, int64_t n_cpu,
    const __half* stage, float* out, int64_t n, int64_t width) {
  const int64_t i = int64_t(blockIdx.x)*4 + threadIdx.x/32;
  if (i>=n) return;
  const auto rank=plan[i]; if (rank<0 || rank>=n_cpu) return;
  for (int64_t j=threadIdx.x%32; j<width; j+=32)
    out[i*width+j]=__half2float(stage[rank*width+j]);
}

__global__ void compact_kernel(const int64_t* ids, const int64_t* plan,
    int64_t n_cpu, int64_t* out, int64_t n) {
  const int64_t i = int64_t(blockIdx.x)*256+threadIdx.x;
  if (i<n && plan[i]>=0 && plan[i]<n_cpu) out[plan[i]]=ids[i];
}

void fetch_cuda(torch::Tensor ids, torch::Tensor mapping, torch::Tensor raw,
                torch::Tensor cached, torch::Tensor plan, int64_t n_cpu,
                torch::Tensor output) {
  TORCH_CHECK(ids.is_cuda() && mapping.is_cuda() && cached.is_cuda() && output.is_cuda(), "GPU inputs required");
  TORCH_CHECK(raw.device().is_cpu() && raw.scalar_type()==torch::kFloat16 && cached.scalar_type()==torch::kFloat16,
              "Externally registered FP16 host storage and FP16 cache required");
  TORCH_CHECK(ids.scalar_type()==torch::kInt64 && mapping.scalar_type()==torch::kInt32 &&
              output.scalar_type()==torch::kFloat32, "Metadata/output dtype mismatch");
  TORCH_CHECK(ids.is_contiguous() && mapping.is_contiguous() && raw.is_contiguous() && cached.is_contiguous() &&
              output.is_contiguous() && raw.size(1)==output.size(1) && output.size(0)==ids.numel(), "Invalid input layout");
  TORCH_CHECK(plan.numel()==0 || (plan.is_cuda() && plan.scalar_type()==torch::kInt64 && plan.numel()>=ids.numel()), "Invalid cold plan");
  c10::cuda::CUDAGuard guard(ids.device());
  if (!ids.numel()) return;
  fetch_kernel<<<(ids.numel()+3)/4,128,0,c10::cuda::getCurrentCUDAStream()>>>(
    ids.data_ptr<int64_t>(),mapping.data_ptr<int32_t>(),
    reinterpret_cast<const __half*>(raw.data_ptr<at::Half>()),
    reinterpret_cast<const __half*>(cached.data_ptr<at::Half>()),
    plan.numel()?plan.data_ptr<int64_t>():nullptr,n_cpu,output.data_ptr<float>(),ids.numel(),raw.size(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void scatter_cuda(torch::Tensor plan, int64_t n_cpu, torch::Tensor stage, torch::Tensor output) {
  TORCH_CHECK(plan.is_cuda() && stage.is_cuda() && output.is_cuda() && plan.scalar_type()==torch::kInt64 &&
              stage.scalar_type()==torch::kFloat16 && output.scalar_type()==torch::kFloat32,
              "Invalid scatter tensors");
  TORCH_CHECK(plan.numel()>=output.size(0) && stage.size(0)>=n_cpu && stage.size(1)==output.size(1), "Invalid scatter shapes");
  c10::cuda::CUDAGuard guard(output.device());
  scatter_kernel<<<(output.size(0)+3)/4,128,0,c10::cuda::getCurrentCUDAStream()>>>(plan.data_ptr<int64_t>(),n_cpu,
    reinterpret_cast<const __half*>(stage.data_ptr<at::Half>()),output.data_ptr<float>(),output.size(0),output.size(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void compact_cuda(torch::Tensor ids, torch::Tensor plan, int64_t n_cpu, torch::Tensor selected) {
  TORCH_CHECK(ids.is_cuda() && plan.is_cuda() && selected.is_cuda() &&
              ids.scalar_type()==torch::kInt64 && plan.scalar_type()==torch::kInt64 &&
              selected.scalar_type()==torch::kInt64 && plan.numel()>=ids.numel() && selected.numel()>=n_cpu, "Invalid compaction");
  c10::cuda::CUDAGuard guard(ids.device());
  compact_kernel<<<(ids.numel()+255)/256,256,0,c10::cuda::getCurrentCUDAStream()>>>(
    ids.data_ptr<int64_t>(),plan.data_ptr<int64_t>(),n_cpu,selected.data_ptr<int64_t>(),ids.numel());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void fetch_async_cuda(torch::Tensor ids, torch::Tensor mapping, torch::Tensor raw,
                      torch::Tensor cached, torch::Tensor plan, torch::Tensor total,
                      double fraction, torch::Tensor output) {
  TORCH_CHECK(ids.is_cuda() && mapping.is_cuda() && cached.is_cuda() && output.is_cuda() &&
              plan.is_cuda() && total.is_cuda(), "GPU inputs required");
  TORCH_CHECK(ids.scalar_type()==torch::kInt64 && mapping.scalar_type()==torch::kInt32 &&
              plan.scalar_type()==torch::kInt64 && total.scalar_type()==torch::kInt64 && total.numel()==1 &&
              raw.device().is_cpu() && raw.scalar_type()==torch::kFloat16 && cached.scalar_type()==torch::kFloat16 &&
              output.scalar_type()==torch::kFloat32, "Invalid async fetch dtypes");
  TORCH_CHECK(ids.is_contiguous() && mapping.is_contiguous() && raw.is_contiguous() && cached.is_contiguous() &&
              output.is_contiguous() && plan.is_contiguous() && raw.size(1)==output.size(1) &&
              output.size(0)==ids.numel() && plan.numel()>=ids.numel() && fraction>=0 && fraction<=1,
              "Invalid async fetch layout/quota");
  c10::cuda::CUDAGuard guard(ids.device());
  if (!ids.numel())return;
  fetch_async_kernel<<<(ids.numel()+3)/4,128,0,c10::cuda::getCurrentCUDAStream()>>>(
    ids.data_ptr<int64_t>(),mapping.data_ptr<int32_t>(),
    reinterpret_cast<const __half*>(raw.data_ptr<at::Half>()),
    reinterpret_cast<const __half*>(cached.data_ptr<at::Half>()),plan.data_ptr<int64_t>(),
    output.data_ptr<float>(),ids.numel(),raw.size(1),total.data_ptr<int64_t>(),fraction);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void compact_async_cuda(torch::Tensor ids, torch::Tensor plan, torch::Tensor total,
                        double fraction, torch::Tensor selected) {
  TORCH_CHECK(ids.is_cuda() && plan.is_cuda() && total.is_cuda() && selected.is_cuda() &&
              ids.scalar_type()==torch::kInt64 && plan.scalar_type()==torch::kInt64 &&
              total.scalar_type()==torch::kInt64 && selected.scalar_type()==torch::kInt64 &&
              total.numel()==1 && selected.numel()>=ids.numel()+1 && plan.numel()>=ids.numel() &&
              fraction>=0 && fraction<=1, "Invalid async compact arguments");
  c10::cuda::CUDAGuard guard(ids.device());
  // Copy capacity instead of synchronizing the launcher to read the count.
  // The host reads only the leading count and initialized valid ID prefix.
  compact_async_kernel<<<(ids.numel()+255)/256,256,0,c10::cuda::getCurrentCUDAStream()>>>(
    ids.data_ptr<int64_t>(),plan.data_ptr<int64_t>(),total.data_ptr<int64_t>(),fraction,
    selected.data_ptr<int64_t>(),ids.numel());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
