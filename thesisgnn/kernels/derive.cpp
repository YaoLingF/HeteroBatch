#include <torch/extension.h>
#include <vector>
#include <cmath>

// Stable O(E+V) transpose and degree preparation for an actual sampled block.
// No sampling or edge ordering of the forward CSC is changed.
std::vector<torch::Tensor> derive(torch::Tensor row, torch::Tensor col, int64_t ns) {
  TORCH_CHECK(row.device().is_cpu() && col.device().is_cpu(), "CPU CSC required");
  TORCH_CHECK(row.scalar_type()==torch::kInt64 && col.scalar_type()==torch::kInt64,
              "int64 CSC required");
  TORCH_CHECK(row.is_contiguous() && col.is_contiguous() && ns>=0, "CSC storage");
  const int64_t nd=row.numel()-1, ne=col.numel();
  const auto* rp=row.data_ptr<int64_t>(); const auto* ci=col.data_ptr<int64_t>();
  TORCH_CHECK(nd>=0 && rp[0]==0 && rp[nd]==ne, "CSC extent");
  auto opt=row.options().pinned_memory(true);
  auto tr=torch::zeros({ns+1},opt), tc=torch::empty({ne},opt);
  auto din=torch::empty({nd}, opt.dtype(torch::kFloat32));
  auto dout=torch::empty({ns}, opt.dtype(torch::kFloat32));
  auto* tp=tr.data_ptr<int64_t>(); auto* ti=tc.data_ptr<int64_t>();
  auto* id=din.data_ptr<float>(); auto* od=dout.data_ptr<float>();
  for(int64_t e=0;e<ne;++e) { TORCH_CHECK(ci[e]>=0 && ci[e]<ns,"column range"); ++tp[ci[e]+1]; }
  for(int64_t s=0;s<ns;++s) {od[s]=float(tp[s+1]);tp[s+1]+=tp[s];}
  std::vector<int64_t> cursor(tp,tp+ns);
  for(int64_t d=0;d<nd;++d) {
    TORCH_CHECK(rp[d]<=rp[d+1],"monotonic CSC");id[d]=float(rp[d+1]-rp[d]);
    for(int64_t e=rp[d];e<rp[d+1];++e)ti[cursor[ci[e]]++]=d;
  }
  return {tr,tc,din,dout};
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
  m.def("derive",&derive,pybind11::call_guard<pybind11::gil_scoped_release>());
}
