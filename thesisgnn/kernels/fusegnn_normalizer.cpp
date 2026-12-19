// Experimental sampled-block adapter; upstream/license are in
// third_party/fusegnn_gat. This binding does not change the native backend.
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <climits>

std::vector<torch::Tensor> gat_gas_edge_weight_cuda(
    torch::Tensor, torch::Tensor, torch::Tensor, float);
std::vector<torch::Tensor> gat_gar_edge_weight_b_cuda(
    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
    torch::Tensor, torch::Tensor, torch::Tensor);

static std::vector<torch::Tensor> forward(
    torch::Tensor scores, torch::Tensor source, torch::Tensor target,
    double negative_slope) {
  TORCH_CHECK(scores.is_cuda() && scores.scalar_type()==torch::kFloat32 &&
      scores.dim()==2 && scores.size(1)==2 && scores.is_contiguous(),
      "Expected contiguous CUDA float32 node scores [N,2]");
  TORCH_CHECK(source.device()==scores.device() && target.device()==scores.device() &&
      source.scalar_type()==torch::kInt32 && target.scalar_type()==torch::kInt32 &&
      source.dim()==1 && target.dim()==1 && source.numel()==target.numel() &&
      source.is_contiguous() && target.is_contiguous(),
      "Expected same-device contiguous int32 source/target vectors");
  TORCH_CHECK(scores.size(0)<=INT_MAX && source.numel()<=INT_MAX,
      "Reference uses 32-bit node and edge indexing");
  TORCH_CHECK(negative_slope>=0 && negative_slope<=1,
      "LeakyReLU slope must be in [0,1]");
  c10::cuda::CUDAGuard guard(scores.device());
  return gat_gas_edge_weight_cuda(scores, source, target,
      static_cast<float>(negative_slope));
}

static std::vector<torch::Tensor> backward(
    torch::Tensor grad_self, torch::Tensor grad_edge, torch::Tensor source,
    torch::Tensor target, torch::Tensor mask, torch::Tensor mask_self,
    torch::Tensor exponent, torch::Tensor exponent_self,
    torch::Tensor denominator, torch::Tensor alpha_self, torch::Tensor alpha) {
  TORCH_CHECK(grad_edge.is_cuda() && grad_edge.scalar_type()==torch::kFloat32 &&
      grad_edge.is_contiguous() && grad_edge.sizes()==alpha.sizes(),
      "Expected contiguous CUDA float32 edge gradients");
  c10::cuda::CUDAGuard guard(grad_edge.device());
  return gat_gar_edge_weight_b_cuda(grad_self, grad_edge, source, target,
      mask, mask_self, exponent, exponent_self, denominator, alpha_self, alpha);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("forward", &forward);
  module.def("backward", &backward);
}
