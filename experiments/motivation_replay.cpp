// Trace-only batch-LRU reference. This is NOT the GPU reference-aware cache.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <cstdint>
#include <list>
#include <unordered_map>
#include <vector>
namespace py=pybind11;
using I32=py::array_t<int32_t,py::array::c_style|py::array::forcecast>;
using I64=py::array_t<int64_t,py::array::c_style|py::array::forcecast>;

py::dict analyze(I32 input,I64 boundaries,int64_t nodes,int64_t capacity,int horizon,bool flush){
 auto ids=input.unchecked<1>();auto off=boundaries.unchecked<1>();
 const int64_t n=ids.shape(0),batches=off.shape(0)-1;
 if(nodes<=0 || capacity<=0 || horizon<0 || off(0)!=0 || off(batches)!=n)throw std::invalid_argument("trace shape/budget");
 std::vector<int32_t> next(n,-1),last(nodes,-1);
 for(int64_t b=batches-1;b>=0;--b){
   for(int64_t j=off(b);j<off(b+1);++j){
     int32_t id=ids(j);if(id<0 || id>=nodes)throw std::invalid_argument("node id");
     next[j]=last[id];last[id]=b;
   }
 }
 // Every trace batch must contain distinct node IDs, as the real sampler does.
 std::list<int32_t> order;
 struct Entry{std::list<int32_t>::iterator it;bool used;};
 std::unordered_map<int32_t,Entry> cache;cache.reserve(capacity*2);
 int64_t hits=0,admissions=0,evicted=0,unused_evicted=0,admitted_no_next=0;
 std::vector<int64_t> batch_hits,batch_admit,batch_unused;
 for(int64_t b=0;b<batches;++b){
   int64_t bh=0,ba=0,bu=0;std::vector<int64_t> misses;
   // Read the entire current batch before any admission/eviction.
   for(int64_t j=off(b);j<off(b+1);++j){
     const int32_t id=ids(j);auto it=cache.find(id);
     if(it!=cache.end()){++bh;it->second.used=true;order.splice(order.end(),order,it->second.it);}
     else misses.push_back(j);
   }
   for(auto j:misses){
     if(horizon && (next[j]<0 || next[j]>b+horizon))continue;
     const int32_t id=ids(j);
     if(cache.find(id)!=cache.end())throw std::invalid_argument("duplicate ID inside a batch");
     if(int64_t(cache.size())>=capacity){
       auto old=cache.find(order.front());++evicted;
       if(!old->second.used){++unused_evicted;++bu;}
       cache.erase(old);order.pop_front();
     }
     order.push_back(id);cache.emplace(id,Entry{std::prev(order.end()),false});
     ++admissions;++ba;if(next[j]<0)++admitted_no_next;
   }
   hits+=bh;batch_hits.push_back(bh);batch_admit.push_back(ba);batch_unused.push_back(bu);
 }
 int64_t unused_live=0;for(auto &item:cache)unused_live+=!item.second.used;
 if(admissions!=evicted+int64_t(cache.size()))throw std::runtime_error("lifetime conservation");
 py::dict result;
 result["requests"]=n;result["hits"]=hits;result["admissions"]=admissions;
 result["evictions"]=evicted;result["unused_evictions"]=unused_evicted;
 result["live_at_end"]=cache.size();result["unused_live_at_end"]=unused_live;
 result["admissions_with_no_next_demand_in_trace"]=admitted_no_next;
 result["closed_lifetimes"]=flush?admissions:evicted;
 result["zero_hit_closed_lifetimes"]=unused_evicted+(flush?unused_live:0);
 result["batch_hits"]=batch_hits;result["batch_admissions"]=batch_admit;result["batch_unused_evictions"]=batch_unused;
 std::vector<py::dict> horizons;
 for(int h:{1,8,16,32}){
   int64_t eligible=0,absent=0;
   for(int64_t b=0;b+h<batches;++b)for(int64_t j=off(b);j<off(b+1);++j){
     ++eligible;absent+=next[j]<0 || next[j]>b+h;
   }
   py::dict r;r["horizon_batches"]=h;r["eligible_cold_requests"]=eligible;r["no_next_within_horizon"]=absent;
   horizons.push_back(r);
 }
 result["reuse_horizons"]=horizons;return result;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("analyze",&analyze);}
