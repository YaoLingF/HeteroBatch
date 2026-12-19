#include <torch/extension.h>
#include <algorithm>
#include <cstring>
#include <vector>
inline uint64_t mix64(uint64_t x){
  x+=0x9e3779b97f4a7c15ULL;x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;
  x=(x^(x>>27))*0x94d049bb133111ebULL;return x^(x>>31);
}
#include "cache_plan.h"
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){
  py::class_<LookaheadCache>(m,"LookaheadCache")
    .def(py::init<int64_t,int64_t,int64_t>())
    .def("observe",&LookaheadCache::observe,py::call_guard<py::gil_scoped_release>())
    .def("plan",&LookaheadCache::plan,py::call_guard<py::gil_scoped_release>())
    .def("reset",&LookaheadCache::reset,py::call_guard<py::gil_scoped_release>());
}
