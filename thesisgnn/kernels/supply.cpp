#include <torch/extension.h>

void fetch_cuda(torch::Tensor ids, torch::Tensor mapping, torch::Tensor raw,
                torch::Tensor cached, torch::Tensor plan, int64_t n_cpu,
                torch::Tensor output);
void scatter_cuda(torch::Tensor plan, int64_t n_cpu, torch::Tensor stage,
                  torch::Tensor output);
void compact_cuda(torch::Tensor ids, torch::Tensor plan, int64_t n_cpu,
                  torch::Tensor selected);
void fetch_async_cuda(torch::Tensor ids, torch::Tensor mapping, torch::Tensor raw,
                      torch::Tensor cached, torch::Tensor plan, torch::Tensor total,
                      double fraction, torch::Tensor output);
void compact_async_cuda(torch::Tensor ids, torch::Tensor plan, torch::Tensor total,
                        double fraction, torch::Tensor selected);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fetch", &fetch_cuda, py::call_guard<py::gil_scoped_release>());
  m.def("scatter", &scatter_cuda, py::call_guard<py::gil_scoped_release>());
  m.def("compact", &compact_cuda, py::call_guard<py::gil_scoped_release>());
  m.def("fetch_async", &fetch_async_cuda, py::call_guard<py::gil_scoped_release>());
  m.def("compact_async", &compact_async_cuda, py::call_guard<py::gil_scoped_release>());
}
