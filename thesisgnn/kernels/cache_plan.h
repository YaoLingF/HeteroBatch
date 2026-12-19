// Exact immutable-feature cache planning. Set associative, bounded lookahead.
// Only completed CPU samples register future requests. No batch waits for lookahead.
#include <mutex>
#include <array>

class LookaheadCache {
  int64_t nodes, slots, sets, base;
  std::vector<uint64_t> future;
  std::vector<int64_t> tags, protected_at;
  std::mutex mutex;
  int64_t serial = 0;
 public:
  LookaheadCache(int64_t n, int64_t capacity, int64_t offset):nodes(n),slots(capacity),
      sets(capacity/4),base(offset),future(n,0),tags(capacity,-1),protected_at(capacity,-1) {
    TORCH_CHECK(n>0 && capacity>=4 && capacity%4==0,"Invalid cache capacity");
  }
  void observe(int64_t batch, torch::Tensor ids) {
    TORCH_CHECK(ids.device().is_cpu() && ids.scalar_type()==torch::kInt64 && ids.is_contiguous(),"CPU IDs");
    std::lock_guard<std::mutex> lock(mutex);
    auto p=ids.data_ptr<int64_t>();const auto bit=uint64_t(1)<<(batch%64);
    for(int64_t i=0;i<ids.numel();++i){TORCH_CHECK(p[i]>=0 && p[i]<nodes,"ID range");future[p[i]]|=bit;}
  }
  std::tuple<torch::Tensor,torch::Tensor,torch::Tensor,int64_t,int64_t> plan(int64_t batch, torch::Tensor ids, bool admit_all=false) {
    std::lock_guard<std::mutex> lock(mutex);++serial;
    auto p=ids.data_ptr<int64_t>();const auto bit=uint64_t(1)<<(batch%64);
    int64_t hits=0,bypassed=0;
    std::vector<int64_t> evict,admit,where;
    // Protect all current hits before choosing any victim. Each input ID occurs once.
    for(int64_t i=0;i<ids.numel();++i){
      const auto id=p[i];future[id]&=~bit;
      int64_t first=(mix64(id)%sets)*4;
      for(int64_t k=first;k<first+4;++k)if(tags[k]==id){protected_at[k]=serial;++hits;break;}
    }
    auto next_distance=[&](int64_t id){
      if(id<0)return 65;
      uint64_t m=future[id];if(!m)return 64;
      const int r=(batch+1)%64;
      const uint64_t rotated=r ? (m>>r)|(m<<(64-r)) : m;
      return int(__builtin_ctzll(rotated))+1;
    };
    for(int64_t i=0;i<ids.numel();++i){
      const auto id=p[i];const int64_t first=(mix64(id)%sets)*4;
      bool hit=false;for(int64_t k=first;k<first+4;++k)if(tags[k]==id){hit=true;break;}
      if(hit)continue;
      if(!admit_all && !future[id]){++bypassed;continue;}
      int64_t victim=-1;int far=-1;
      for(int64_t k=first;k<first+4;++k)if(protected_at[k]!=serial){
        const int distance=next_distance(tags[k]);
        if(distance>far){far=distance;victim=k;}
      }
      if(victim<0 || (!admit_all && far<next_distance(id))){++bypassed;continue;}
      if(tags[victim]>=0)evict.push_back(tags[victim]);
      tags[victim]=id;protected_at[victim]=serial;admit.push_back(id);where.push_back(base+victim);
    }
    auto copy=[](const std::vector<int64_t>& values){
      auto t=torch::empty({int64_t(values.size())},torch::TensorOptions().dtype(torch::kInt64).pinned_memory(true));
      if(!values.empty())std::memcpy(t.data_ptr<int64_t>(),values.data(),values.size()*8);return t;
    };
    return {copy(evict),copy(admit),copy(where),hits,bypassed};
  }
  torch::Tensor reset(){
    std::lock_guard<std::mutex> lock(mutex);
    std::vector<int64_t> live;for(auto id:tags)if(id>=0)live.push_back(id);
    std::fill(tags.begin(),tags.end(),-1);std::fill(future.begin(),future.end(),0);
    auto result=torch::empty({int64_t(live.size())},torch::TensorOptions().dtype(torch::kInt64).pinned_memory(true));
    if(!live.empty())std::memcpy(result.data_ptr<int64_t>(),live.data(),live.size()*8);
    return result;
  }
};
