#include <torch/extension.h>
#include <cmath>
#include <vector>
using T = torch::Tensor;
std::vector<T> attention_normalizer_cuda(T left, T right, T row, T col, T eid, double slope);

std::vector<T> forward(T left, T right, T row, T col, T eid, double slope) {
  for (const auto& t : {left, right, row, col}) {
    TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.device() == left.device(),
                "Contiguous same-device CUDA tensors required");
  }
  // DGL can expose an absent EID mapping as a CPU NullArray. No payload is
  // read from that sentinel; nonempty mappings must be on the CUDA device.
  TORCH_CHECK(eid.is_contiguous() && (eid.numel() == 0 || (eid.is_cuda() && eid.device() == left.device())),
              "Nonempty EID mapping must be contiguous and on the score device");
  TORCH_CHECK(left.scalar_type() == torch::kFloat32 && right.scalar_type() == torch::kFloat32,
              "FP32 node scores required");
  TORCH_CHECK(left.dim() == 3 && right.dim() == 3 && left.size(1) == 1 && left.size(2) == 1 &&
              right.size(1) == 1 && right.size(2) == 1 && right.size(0) <= left.size(0),
              "Single-head destination-prefix node scores required");
  TORCH_CHECK(row.scalar_type() == torch::kInt64 && col.scalar_type() == torch::kInt64 &&
              eid.scalar_type() == torch::kInt64 && row.dim() == 1 && col.dim() == 1 && eid.dim() == 1 &&
              row.numel() == right.size(0) + 1 && (eid.numel() == 0 || eid.numel() == col.numel()),
              "Actual CSC/local EID extents required");
  TORCH_CHECK(std::isfinite(slope) && slope > 0 && slope < 1, "Invalid Leaky slope");
  return attention_normalizer_cuda(left, right, row, col, eid, slope);
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("forward", &forward); }
