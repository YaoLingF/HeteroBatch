// CPU cold-feature gathering with an explicit per-call OpenMP affinity domain.
// Persistent OpenMP workers otherwise keep the mask from an earlier quota.
#include <torch/extension.h>
#include <atomic>
#include <cstring>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <omp.h>

static void gather_into(torch::Tensor raw, torch::Tensor ids, torch::Tensor out,
                        int64_t threads, int64_t distance) {
  TORCH_CHECK(raw.device().is_cpu() && ids.device().is_cpu() && out.device().is_cpu(), "CPU tensors required");
  TORCH_CHECK(raw.scalar_type()==torch::kFloat16 && out.scalar_type()==torch::kFloat16 &&
    ids.scalar_type()==torch::kInt64 && raw.dim()==2 && out.dim()==2 && raw.size(1)==out.size(1) &&
    ids.numel()<=out.size(0) && raw.is_contiguous() && ids.is_contiguous() && out.is_contiguous(), "gather layout");
  TORCH_CHECK(threads>=1 && threads<=64 && distance>=0, "gather settings");
  const auto width=raw.size(1), count=ids.numel(), rows=raw.size(0);
  const auto sel=ids.data_ptr<int64_t>();
  for(int64_t i=0;i<count;++i)TORCH_CHECK(sel[i]>=0 && sel[i]<rows,"Cold ID out of bounds");
  const auto src=raw.data_ptr<at::Half>();auto dst=out.data_ptr<at::Half>();
  const int64_t bytes=width*sizeof(at::Half);
  auto copy_row=[&](int64_t i){
    if(i+distance<count){
      const char* p=reinterpret_cast<const char*>(src+sel[i+distance]*width);
      for(int64_t b=0;b<bytes;b+=64)__builtin_prefetch(p+b,0,3);
    }
    std::memcpy(dst+i*width,src+sel[i]*width,bytes);
  };
  if(count<1024 || threads==1){for(int64_t i=0;i<count;++i)copy_row(i);return;}
  cpu_set_t allowed;
  TORCH_CHECK(sched_getaffinity(0,sizeof(allowed),&allowed)==0,"get gather affinity");
  std::atomic<int> failure{0};
  #pragma omp parallel num_threads(threads)
  {
    if(sched_setaffinity(0,sizeof(allowed),&allowed)!=0)failure.store(1);
    #pragma omp for schedule(static)
    for(int64_t i=0;i<count;++i)copy_row(i);
  }
  TORCH_CHECK(!failure.load(),"set gather worker affinity");
}

static torch::Tensor gather_mlp(torch::Tensor raw,torch::Tensor ids,int64_t threads,int64_t distance){
  auto out=torch::empty({ids.numel(),raw.size(1)},raw.options().pinned_memory(true));
  gather_into(raw,ids,out,threads,distance);return out;
}

static std::vector<std::vector<int64_t>> inspect_affinity(int threads){
  TORCH_CHECK(threads>=1 && threads<=64,"threads");
  cpu_set_t allowed;
  TORCH_CHECK(sched_getaffinity(0,sizeof(allowed),&allowed)==0,"get affinity");
  std::vector<std::vector<int64_t>> result(threads);
  std::atomic<int> failure{0};
  #pragma omp parallel num_threads(threads)
  {
    if(sched_setaffinity(0,sizeof(allowed),&allowed)!=0)failure.store(1);
    auto& row=result[omp_get_thread_num()];row.push_back(syscall(SYS_gettid));
    cpu_set_t actual;
    if(sched_getaffinity(0,sizeof(actual),&actual)!=0)failure.store(1);
    else for(int cpu=0;cpu<CPU_SETSIZE;++cpu)if(CPU_ISSET(cpu,&actual))row.push_back(cpu);
  }
  TORCH_CHECK(!failure.load(),"affinity audit failed");return result;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){
  m.def("gather_mlp",&gather_mlp,pybind11::call_guard<pybind11::gil_scoped_release>());
  m.def("gather_into",&gather_into,pybind11::call_guard<pybind11::gil_scoped_release>());
  m.def("inspect_affinity",&inspect_affinity,pybind11::call_guard<pybind11::gil_scoped_release>());
}
