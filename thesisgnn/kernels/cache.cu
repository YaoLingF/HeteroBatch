#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>

__global__ void fill_cache(const int64_t* ids,const int64_t* slots,int32_t* map,
                          const __half* raw,__half* cached,int64_t n,int64_t width){
  const int64_t i=int64_t(blockIdx.x)*4+threadIdx.x/32;
  if(i>=n)return;
  const auto id=ids[i],slot=slots[i];
  for(int j=threadIdx.x%32;j<width;j+=32)cached[slot*width+j]=raw[id*width+j];
  // The consumer launches later on this same stream, after all writes complete.
  if(threadIdx.x%32==0)map[id]=int32_t(slot);
}
void fill(torch::Tensor ids,torch::Tensor slots,torch::Tensor map,torch::Tensor raw,torch::Tensor cached){
  TORCH_CHECK(ids.is_cuda() && slots.is_cuda() && map.is_cuda() && cached.is_cuda(),"GPU metadata/cache");
  TORCH_CHECK(ids.scalar_type()==torch::kInt64 && slots.scalar_type()==torch::kInt64 && map.scalar_type()==torch::kInt32,"Metadata types");
  TORCH_CHECK(raw.device().is_cpu() && raw.scalar_type()==torch::kFloat16 && cached.scalar_type()==torch::kFloat16,"FP16 values");
  TORCH_CHECK(ids.numel()==slots.numel() && raw.size(1)==cached.size(1),"Shapes");
  if(!ids.numel())return;
  fill_cache<<<(ids.numel()+3)/4,128,0,c10::cuda::getCurrentCUDAStream()>>>(ids.data_ptr<int64_t>(),slots.data_ptr<int64_t>(),
    map.data_ptr<int32_t>(),reinterpret_cast<const __half*>(raw.data_ptr<at::Half>()),
    reinterpret_cast<__half*>(cached.data_ptr<at::Half>()),ids.numel(),raw.size(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("fill",&fill);}
