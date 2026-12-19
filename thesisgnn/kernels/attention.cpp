#include <torch/extension.h>
#include <cmath>
#include <vector>

using T = torch::Tensor;
std::vector<T> fused_order_forward_cuda(T f, T l, T r, T row, T col, T eid, double slope);

std::vector<T> forward(T f, T l, T r, T row, T col, T eid, double slope) {
  for (const auto& t : {f, l, r, row, col, eid}) {
    TORCH_CHECK(t.is_cuda() && t.is_contiguous(), "Contiguous CUDA tensors required");
    TORCH_CHECK(t.device() == f.device(), "Tensor devices differ");
  }
  TORCH_CHECK(f.scalar_type() == torch::kFloat32 && l.scalar_type() == torch::kFloat32 &&
              r.scalar_type() == torch::kFloat32, "FP32 projected features/scores required");
  TORCH_CHECK(row.scalar_type() == torch::kInt64 && col.scalar_type() == torch::kInt64 &&
              eid.scalar_type() == torch::kInt64, "Int64 CSC/local EIDs required");
  TORCH_CHECK(f.dim() == 3 && f.size(1) == 1 && f.size(2) > 0 && f.size(2) <= 256,
              "Single-head projected tensor (N,1,D), 1<=D<=256 required");
  TORCH_CHECK(l.dim() == 3 && l.size(0) == f.size(0) && l.size(1) == 1 && l.size(2) == 1 &&
              r.dim() == 3 && r.size(0) <= f.size(0) && r.size(1) == 1 && r.size(2) == 1,
              "Single-head source/destination score shapes differ");
  TORCH_CHECK(row.dim() == 1 && row.numel() == r.size(0) + 1 && col.dim() == 1 &&
              eid.dim() == 1 && (eid.numel() == 0 || eid.numel() == col.numel()),
              "Actual CSC/local EID shapes differ");
  TORCH_CHECK(std::isfinite(slope) && slope > 0 && slope < 1, "Leaky slope must be in (0,1)");
  // These arrays must come from the validated immutable DGLBlock. Payload index
  // validity/permutation is the original graph constructor's contract; no GPU
  // max/.item()/hidden synchronization is inserted into this operator.
  return fused_order_forward_cuda(f, l, r, row, col, eid, slope);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("forward", &forward);
}
