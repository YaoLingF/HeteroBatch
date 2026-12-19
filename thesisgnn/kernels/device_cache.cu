#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>

__device__ __forceinline__ unsigned long long hash_id(unsigned long long x){
  x+=0x9e3779b97f4a7c15ULL;x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;
  x=(x^(x>>27))*0x94d049bb133111ebULL;return x^(x>>31);
}
// Reuse the cold (negative) domain of the existing residency map as an exact
// count of registered, not yet consumed CPU requests: value = -1 - count.
__global__ void observe_kernel(const int64_t* ids,int32_t* map,int64_t n){
  const int64_t i=int64_t(blockIdx.x)*256+threadIdx.x;
  if(i<n)atomicSub(map+ids[i],1);
}
__global__ void fetch_kernel(const int64_t* ids,int32_t* map,const __half* raw,const __half* cached,
  const int64_t* plan,int64_t n_cpu,float* out,int64_t n,int64_t width,const int64_t* tags,
  int32_t* ages,int64_t sets,int64_t base,int batch,bool registered,int32_t* stats){
  const int64_t i=int64_t(blockIdx.x)*4+threadIdx.x/32;
  if(i>=n)return;
  const int lane=threadIdx.x%32;const auto id=ids[i];const int32_t slot=map[id];
  if(slot<0 && registered && lane==0)atomicAdd(map+id,1);
  if(plan && plan[i]>=0 && plan[i]<n_cpu)return;
  const __half* source=nullptr;
  if(slot>=0)source=cached+int64_t(slot)*width;
  else {
    int64_t found=-1;const int64_t first=(hash_id(id)%sets)*4;
    for(int k=0;k<4;++k)if(tags[first+k]==id){found=first+k;break;}
    source=found>=0?cached+(base+found)*width:raw+id*width;
    if(lane==0){atomicAdd(stats+(found>=0?0:1),1);if(found>=0)ages[found]=batch;}
  }
  for(int j=lane;j<width;j+=32)out[i*width+j]=__half2float(source[j]);
}
// Runs only after the complete input fill (and optional CPU scatter) has
// finished. Cache eviction can no longer corrupt any current input reader.
__global__ void admit_kernel(const int64_t* ids,const int32_t* map,const float* x,__half* cached,
  int64_t* tags,int32_t* ages,int32_t* locks,int64_t sets,int64_t base,int64_t n,int64_t width,
  int batch,bool all,int32_t* stats){
  const int64_t i=int64_t(blockIdx.x)*4+threadIdx.x/32;
  if(i>=n)return;
  const int lane=threadIdx.x%32;const auto id=ids[i];const int32_t residency=map[id];
  if(residency>=0 || (!all && residency>=-1))return;
  const int64_t set=hash_id(id)%sets,first=set*4;
  int won=0;if(lane==0)won=atomicCAS(locks+set,0,1)==0;
  won=__shfl_sync(0xffffffff,won,0);
  if(!won)return; // Opportunistic admission; never spin on another warp.
  int victim=-1;
  if(lane==0){
    bool present=false;for(int k=0;k<4;++k)if(tags[first+k]==id)present=true;
    if(!present){
      long long best=-1;
      for(int k=0;k<4;++k){
        const int64_t old=tags[first+k];
        const bool no_future=old<0 || map[old]>=-1;
        const long long score=old<0?(1LL<<62):((no_future?1LL:0LL)<<40)+batch-ages[first+k];
        if(score>best){best=score;victim=k;}
      }
    }
  }
  victim=__shfl_sync(0xffffffff,victim,0);
  if(victim>=0){
    const int64_t slot=first+victim;
    for(int j=lane;j<width;j+=32)cached[(base+slot)*width+j]=__float2half(x[i*width+j]);
    __syncwarp();__threadfence();
    if(lane==0){tags[slot]=id;ages[slot]=batch;atomicAdd(stats+2,1);}
  }
  __syncwarp();if(lane==0)atomicExch(locks+set,0);
}
// Resolve once per input row, before raw-feature aggregation. The resulting
// local slots remain valid until the following admission kernel on this stream.
__global__ void resolve_kernel(const int64_t* ids,int32_t* map,const int64_t* plan,
 int64_t n_cpu,int32_t* out,int64_t n,const int64_t* tags,int32_t* ages,
 int64_t sets,int64_t base,int batch,bool registered,int32_t* stats){
 const int64_t i=int64_t(blockIdx.x)*256+threadIdx.x;if(i>=n)return;
 const auto id=ids[i];const auto slot=map[id];out[i]=slot>=0?slot:-1;
 if(slot>=0)return;
 if(registered)atomicAdd(map+id,1);
 if(plan && plan[i]>=0 && plan[i]<n_cpu)return;
 const int64_t first=(hash_id(id)%sets)*4;int64_t found=-1;
 for(int k=0;k<4;++k)if(tags[first+k]==id){found=first+k;break;}
 if(found>=0){out[i]=base+found;ages[found]=batch;}
 atomicAdd(stats+(found>=0?0:1),1);
}
__global__ void admit_raw_kernel(const int64_t* ids,const int32_t* map,const __half* raw,
 const int64_t* plan,const __half* stage,int64_t n_cpu,__half* cached,
 int64_t* tags,int32_t* ages,int32_t* locks,int64_t sets,int64_t base,int64_t n,int64_t width,
 int batch,bool all,int32_t* stats){
 const int64_t i=int64_t(blockIdx.x)*4+threadIdx.x/32;if(i>=n)return;
 const int lane=threadIdx.x%32;const auto id=ids[i];const int32_t residency=map[id];
 if(residency>=0 || (!all && residency>=-1))return;
 const int64_t set=hash_id(id)%sets,first=set*4;
 int won=0;if(lane==0)won=atomicCAS(locks+set,0,1)==0;
 won=__shfl_sync(0xffffffff,won,0);if(!won)return;
 int victim=-1;
 if(lane==0){
   bool present=false;for(int k=0;k<4;++k)if(tags[first+k]==id)present=true;
   if(!present){long long best=-1;for(int k=0;k<4;++k){
     const int64_t old=tags[first+k];const bool no_future=old<0 || map[old]>=-1;
     const long long score=old<0?(1LL<<62):((no_future?1LL:0LL)<<40)+batch-ages[first+k];
     if(score>best){best=score;victim=k;}
   }}
 }
 victim=__shfl_sync(0xffffffff,victim,0);
 if(victim>=0){
   const int64_t slot=first+victim;
   const __half* source=(n_cpu && plan[i]>=0 && plan[i]<n_cpu)?stage+plan[i]*width:raw+id*width;
   for(int j=lane;j<width;j+=32)cached[(base+slot)*width+j]=source[j];
   __syncwarp();__threadfence();
   if(lane==0){tags[slot]=id;ages[slot]=batch;atomicAdd(stats+2,1);}
 }
 __syncwarp();if(lane==0)atomicExch(locks+set,0);
}
void observe(torch::Tensor ids,torch::Tensor map){
  TORCH_CHECK(ids.is_cuda() && ids.scalar_type()==torch::kInt64 && map.scalar_type()==torch::kInt32,"metadata");
  if(ids.numel())observe_kernel<<<(ids.numel()+255)/256,256,0,c10::cuda::getCurrentCUDAStream()>>>(ids.data_ptr<int64_t>(),map.data_ptr<int32_t>(),ids.numel());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void fetch(torch::Tensor ids,torch::Tensor map,torch::Tensor raw,torch::Tensor cached,torch::Tensor plan,
 int64_t n_cpu,torch::Tensor out,torch::Tensor tags,torch::Tensor ages,int64_t base,int64_t batch,bool registered,torch::Tensor stats){
  TORCH_CHECK(ids.is_cuda() && map.is_cuda() && cached.is_cuda() && out.is_cuda() && raw.device().is_cpu(),"devices");
  TORCH_CHECK(raw.scalar_type()==torch::kFloat16 && cached.scalar_type()==torch::kFloat16 && out.scalar_type()==torch::kFloat32,"feature types");
  TORCH_CHECK(out.size(0)==ids.numel() && out.size(1)==raw.size(1) && tags.numel()%4==0,"shapes");
  fetch_kernel<<<(ids.numel()+3)/4,128,0,c10::cuda::getCurrentCUDAStream()>>>(ids.data_ptr<int64_t>(),map.data_ptr<int32_t>(),
    reinterpret_cast<const __half*>(raw.data_ptr<at::Half>()),reinterpret_cast<const __half*>(cached.data_ptr<at::Half>()),
    plan.numel()?plan.data_ptr<int64_t>():nullptr,n_cpu,out.data_ptr<float>(),ids.numel(),raw.size(1),tags.data_ptr<int64_t>(),
    ages.data_ptr<int32_t>(),tags.numel()/4,base,batch,registered,stats.data_ptr<int32_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void admit(torch::Tensor ids,torch::Tensor map,torch::Tensor x,torch::Tensor cached,torch::Tensor tags,
 torch::Tensor ages,torch::Tensor locks,int64_t base,int64_t batch,bool all,torch::Tensor stats){
  admit_kernel<<<(ids.numel()+3)/4,128,0,c10::cuda::getCurrentCUDAStream()>>>(ids.data_ptr<int64_t>(),map.data_ptr<int32_t>(),
    x.data_ptr<float>(),reinterpret_cast<__half*>(cached.data_ptr<at::Half>()),tags.data_ptr<int64_t>(),ages.data_ptr<int32_t>(),
    locks.data_ptr<int32_t>(),locks.numel(),base,ids.numel(),x.size(1),batch,all,stats.data_ptr<int32_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
torch::Tensor resolve(torch::Tensor ids,torch::Tensor map,torch::Tensor plan,int64_t n_cpu,
 torch::Tensor tags,torch::Tensor ages,int64_t base,int64_t batch,bool registered,torch::Tensor stats){
 auto result=torch::empty({ids.numel()},map.options());
 resolve_kernel<<<(ids.numel()+255)/256,256,0,c10::cuda::getCurrentCUDAStream()>>>(ids.data_ptr<int64_t>(),
  map.data_ptr<int32_t>(),plan.numel()?plan.data_ptr<int64_t>():nullptr,n_cpu,result.data_ptr<int32_t>(),ids.numel(),
  tags.data_ptr<int64_t>(),ages.data_ptr<int32_t>(),tags.numel()/4,base,batch,registered,stats.data_ptr<int32_t>());
 C10_CUDA_KERNEL_LAUNCH_CHECK();return result;
}
void admit_raw(torch::Tensor ids,torch::Tensor map,torch::Tensor raw,torch::Tensor plan,torch::Tensor stage,
 int64_t n_cpu,torch::Tensor cached,torch::Tensor tags,torch::Tensor ages,torch::Tensor locks,
 int64_t base,int64_t batch,bool all,torch::Tensor stats){
 admit_raw_kernel<<<(ids.numel()+3)/4,128,0,c10::cuda::getCurrentCUDAStream()>>>(ids.data_ptr<int64_t>(),map.data_ptr<int32_t>(),
  reinterpret_cast<const __half*>(raw.data_ptr<at::Half>()),plan.numel()?plan.data_ptr<int64_t>():nullptr,
  reinterpret_cast<const __half*>(stage.data_ptr<at::Half>()),n_cpu,reinterpret_cast<__half*>(cached.data_ptr<at::Half>()),
  tags.data_ptr<int64_t>(),ages.data_ptr<int32_t>(),locks.data_ptr<int32_t>(),locks.numel(),base,ids.numel(),
  raw.size(1),batch,all,stats.data_ptr<int32_t>());
 C10_CUDA_KERNEL_LAUNCH_CHECK();
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("observe",&observe);m.def("fetch",&fetch);m.def("admit",&admit);
 m.def("resolve",&resolve);m.def("admit_raw",&admit_raw);}
