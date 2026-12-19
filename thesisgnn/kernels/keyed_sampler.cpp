// Derived from src/mlp_sampler.cpp; experimental node/hop-keyed Floyd mode.
// Memory-level-parallel (MLP) neighbor sampler.
//
// The ordinary, non-keyed mode produces bit-identical output to
// gnnlab/flat_sample.cpp (SALIENT-derived
// flat layout, corrected Floyd draws from a thread_local mt19937 seeded per
// batch, first-touch local IDs, per-row local-ID-sorted CSC). Only the memory
// access schedule changes: each hop runs as a software pipeline over chunks of
// destinations so that the dependent random loads rowptr -> col -> dedup map of
// many destinations are in flight together instead of one at a time. The
// node/hop-keyed mode intentionally uses different draws and cross-batch
// correlation; it does not promise identical samples to the ordinary mode.
//
// `ref` is a plain (non-pipelined) copy of the same algorithm using the same
// direct-indexed epoch map, compiled with the same flags, for A/B timing.
#include <torch/extension.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <memory>
#include <random>
#include <tuple>
#include <vector>

namespace {

using Adjs = std::vector<std::tuple<torch::Tensor, torch::Tensor, torch::Tensor,
                                    std::pair<int64_t, int64_t>>>;

thread_local std::mt19937 gen;
thread_local bool keyed_mode = false;
thread_local uint64_t keyed_seed = 0, keyed_hop = 0;
inline uint64_t mix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}
inline uint64_t bounded64(uint64_t& counter, uint64_t bound) {
  const uint64_t threshold = -bound % bound;
  uint64_t x;
  do { x = mix64(counter++); } while (x < threshold);
  return x % bound;
}


// Direct-indexed dedup map: entry = (epoch << 21) | local. One per thread,
// sized to the node count; bumping the epoch invalidates all entries in O(1).
constexpr uint32_t LOCAL_BITS = 21, LOCAL_MASK = (1u << LOCAL_BITS) - 1;
constexpr uint32_t MAX_EPOCH = (1u << (32 - LOCAL_BITS)) - 1;
struct EpochMap {
  std::unique_ptr<uint32_t[]> entry;
  int64_t nodes = 0;
  uint32_t epoch = 0;
  void begin(int64_t n) {
    if (n != nodes) { entry.reset(new uint32_t[n]()); nodes = n; epoch = 0; }
    if (epoch == MAX_EPOCH) { std::fill_n(entry.get(), n, 0u); epoch = 1; } else { ++epoch; }
  }
};
thread_local EpochMap emap;

// Optional residency classification fused into first-touch insertion. When
// `hot` is set, every new local node gets position -1 (GPU-cached) or the next
// cold slot, in local-ID order: exactly the output of the producer's separate
// plan pass (gnnlab/cold_compact.cpp), but computed by the parallel sampler
// workers while the dedup-map line is already being touched.
struct Residency {
  const bool* hot = nullptr;
  std::vector<int64_t> pos, cold;
};
thread_local Residency res;

inline void prefetch(const void* p) { __builtin_prefetch(p, 0, 3); }
inline void prefetch_w(const void* p) { __builtin_prefetch(p, 1, 3); }

// Grow-only, uninitialised per-thread scratch. Per-call std::vector(n) both
// zero-fills and, above glibc's mmap threshold, maps/unmaps pages every hop;
// the munmap TLB-shootdown IPIs land on the training thread's core too.
struct Scratch {
  std::unique_ptr<int64_t[]> p;
  size_t cap = 0;
  int64_t* get(size_t n) {
    if (n > cap) { cap = n + n / 4 + 1024; p.reset(new int64_t[cap]); }
    return p.get();
  }
};
thread_local Scratch s_beg, s_deg, s_edge, s_glob;
thread_local std::vector<int64_t> s_ids;  // cleared per call, capacity kept

// Insert global -> local (first touch assigns the next local ID).
inline int64_t insert(int64_t global, std::vector<int64_t>& ids) {
  uint32_t& v = emap.entry[global];
  if ((v >> LOCAL_BITS) == emap.epoch) return v & LOCAL_MASK;
  const auto local = static_cast<int64_t>(ids.size());
  TORCH_CHECK(local <= LOCAL_MASK, "Too many sampled nodes for 21-bit local IDs");
  v = (emap.epoch << LOCAL_BITS) | static_cast<uint32_t>(local);
  ids.push_back(global);
  if (res.hot) {
    if (res.hot[global]) res.pos.push_back(-1);
    else { res.pos.push_back(static_cast<int64_t>(res.cold.size())); res.cold.push_back(global); }
  }
  return local;
}

// Keys within one row are distinct (deduplicated graph), so any correct sort
// matches the reference std::sort output exactly.
inline void sort_pairs(std::pair<int64_t, int64_t>* a, int64_t n) {
  for (int64_t i = 1; i < n; ++i) {
    auto x = a[i]; int64_t j = i - 1;
    while (j >= 0 && a[j].first > x.first) { a[j + 1] = a[j]; --j; }
    a[j + 1] = x;
  }
}

struct Hop { torch::Tensor row, col, eid; };

// ---------------------------------------------------------------- reference
Hop ref_hop(const int64_t* rp, const int64_t* cp, int64_t rows, std::vector<int64_t>& ids,
            int64_t fanout, bool pin, const torch::TensorOptions& opt) {
  const auto D = static_cast<int64_t>(ids.size());
  auto row = torch::empty({D + 1}, opt.pinned_memory(pin));
  auto orp = row.data_ptr<int64_t>(); orp[0] = 0;
  for (int64_t i = 0; i < D; ++i) {
    TORCH_CHECK(ids[i] >= 0 && ids[i] + 1 < rows, "Destination ID out of bounds");
    const auto deg = rp[ids[i] + 1] - rp[ids[i]];
    orp[i + 1] = orp[i] + (fanout < 0 ? deg : std::min(deg, fanout));
  }
  const auto E = orp[D];
  auto col = torch::empty({E}, opt.pinned_memory(pin));
  auto eid = torch::empty({E}, opt.pinned_memory(pin));
  auto ocp = col.data_ptr<int64_t>(); auto oep = eid.data_ptr<int64_t>();
  ids.reserve(D + E);
  std::vector<int64_t> selected; std::vector<std::pair<int64_t, int64_t>> scratch;
  for (int64_t i = 0; i < D; ++i) {
    const auto begin = rp[ids[i]], deg = rp[ids[i] + 1] - begin, count = orp[i + 1] - orp[i];
    selected.clear(); scratch.clear();
    if (fanout < 0 || deg <= fanout) {
      for (int64_t j = 0; j < deg; ++j) selected.push_back(j);
    } else {
      for (int64_t j = deg - fanout; j < deg; ++j) {
        const auto option = static_cast<int64_t>(gen() % (j + 1));
        selected.push_back(std::find(selected.begin(), selected.end(), option) == selected.end() ? option : j);
      }
    }
    for (auto off : selected) {
      const auto edge = begin + off;
      scratch.emplace_back(insert(cp[edge], ids), edge);
    }
    std::sort(scratch.begin(), scratch.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    for (int64_t j = 0; j < count; ++j) { ocp[orp[i] + j] = scratch[j].first; oep[orp[i] + j] = scratch[j].second; }
  }
  return {row, col, eid};
}

// ---------------------------------------------------------------- pipelined
// policy 0: exact (corrected Floyd, bit-identical to the reference sampler)
// policy 1: cyclic window. Rows with degree d > fanout k and d >= tau take the
//           k consecutive edge positions starting at a uniformly random offset
//           o (wrapping at the row end): one RNG draw per row, contiguous
//           reads. Every edge of the row is selected with probability exactly
//           k/d, as under simple random sampling; only the joint (pairwise)
//           distribution differs. Shorter rows keep the exact Floyd draws.
// policy 2: first-k (no RNG, biased): speed-of-light diagnostic only.
struct Knobs { int64_t pf_rows = 16, chunk = 32, policy = 0, tau = 0; };

Hop mlp_hop(const int64_t* rp, const int64_t* cp, int64_t rows, std::vector<int64_t>& ids,
            int64_t fanout, bool pin, const torch::TensorOptions& opt, const Knobs& k) {
  const auto D = static_cast<int64_t>(ids.size());
  auto row = torch::empty({D + 1}, opt.pinned_memory(pin));
  auto orp = row.data_ptr<int64_t>(); orp[0] = 0;
  // Pass 1: rowptr reads with prefetch; keep begin/degree so pass 2 does not
  // re-read rowptr (the reference reads it twice per destination).
  int64_t* beg = s_beg.get(D);
  int64_t* deg = s_deg.get(D);
  const int64_t* id = ids.data();
  for (int64_t i = 0; i < std::min(D, k.pf_rows); ++i) prefetch(rp + id[i]);
  for (int64_t i = 0; i < D; ++i) {
    if (i + k.pf_rows < D) prefetch(rp + id[i + k.pf_rows]);
    TORCH_CHECK(id[i] >= 0 && id[i] + 1 < rows, "Destination ID out of bounds");
    const auto b = rp[id[i]], d = rp[id[i] + 1] - b;
    beg[i] = b; deg[i] = d;
    orp[i + 1] = orp[i] + (fanout < 0 ? d : std::min(d, fanout));
  }
  const auto E = orp[D];
  auto col = torch::empty({E}, opt.pinned_memory(pin));
  auto eid = torch::empty({E}, opt.pinned_memory(pin));
  auto ocp = col.data_ptr<int64_t>(); auto oep = eid.data_ptr<int64_t>();
  ids.reserve(D + E);
  // edge[] holds absolute edge positions (written by stage A), glob[] the
  // neighbour global IDs (stage B). Both are flat over this hop's E edges.
  int64_t* edge = s_edge.get(E);
  int64_t* glob = s_glob.get(E);
  // Stage A (chunk c): draw offsets in destination order -> identical RNG
  // stream; prefetch col lines. Stage B (chunk c-1): load col values, prefetch
  // dedup-map entries. Stage C (chunk c-2): ordered inserts + sorted output.
  const int64_t C = std::max<int64_t>(1, k.chunk);
  const int64_t chunks = (D + C - 1) / C;
  std::vector<int64_t> tmp; std::vector<std::pair<int64_t, int64_t>> scratch;
  auto stageA = [&](int64_t c) {
    const auto lo = c * C, hi = std::min(D, lo + C);
    for (int64_t i = lo; i < hi; ++i) {
      const auto b = beg[i], d = deg[i];
      int64_t* out = edge + orp[i];
      if (fanout < 0 || d <= fanout) {
        for (int64_t j = 0; j < d; ++j) out[j] = b + j;
        for (int64_t j = 0; j < d; j += 8) prefetch(cp + b + j);
      } else if (k.policy != 0 && d >= k.tau) {
        // Contiguous run(s): [o, min(o+fanout, d)) then the wrapped prefix.
        const int64_t o = k.policy == 1 ? static_cast<int64_t>(gen() % static_cast<uint64_t>(d)) : 0;
        const int64_t first = std::min(fanout, d - o);
        for (int64_t j = 0; j < first; ++j) out[j] = b + o + j;
        for (int64_t j = first; j < fanout; ++j) out[j] = b + (j - first);
        for (int64_t j = 0; j < first; j += 8) prefetch(cp + b + o + j);
        prefetch(cp + b + o + first - 1);
        if (first < fanout) { prefetch(cp + b); prefetch(cp + b + fanout - first - 1); }
      } else {
        tmp.clear();
        uint64_t counter = mix64(keyed_seed ^ mix64(static_cast<uint64_t>(ids[i])) ^ mix64(keyed_hop + 1234567));
        for (int64_t j = d - fanout; j < d; ++j) {
          const auto option = static_cast<int64_t>(keyed_mode ? bounded64(counter, j+1) : gen() % (j + 1));
          tmp.push_back(std::find(tmp.begin(), tmp.end(), option) == tmp.end() ? option : j);
        }
        for (int64_t j = 0; j < fanout; ++j) { out[j] = b + tmp[j]; prefetch(cp + out[j]); }
      }
    }
  };
  auto stageB = [&](int64_t c) {
    const auto lo = orp[c * C], hi = orp[std::min(D, (c + 1) * C)];
    uint32_t* entry = emap.entry.get();
    const bool* hot = res.hot;
    for (int64_t e = lo; e < hi; ++e) {
      const auto g = cp[edge[e]]; glob[e] = g; prefetch_w(entry + g);
      if (hot) prefetch(hot + g);
    }
  };
  auto stageC = [&](int64_t c) {
    const auto lo = c * C, hi = std::min(D, lo + C);
    for (int64_t i = lo; i < hi; ++i) {
      const auto s = orp[i], n = orp[i + 1] - s;
      scratch.resize(n);
      for (int64_t j = 0; j < n; ++j) {
        const auto g = glob[s + j];
        TORCH_CHECK(g >= 0 && g < emap.nodes, "Neighbour ID out of bounds");
        scratch[j] = {insert(g, ids), edge[s + j]};
      }
      sort_pairs(scratch.data(), n);
      for (int64_t j = 0; j < n; ++j) { ocp[s + j] = scratch[j].first; oep[s + j] = scratch[j].second; }
    }
  };
  for (int64_t c = 0; c < chunks + 2; ++c) {
    if (c < chunks) stageA(c);
    if (c >= 1 && c - 1 < chunks) stageB(c - 1);
    if (c >= 2) stageC(c - 2);
  }
  return {row, col, eid};
}

std::pair<torch::Tensor, Adjs> sample_impl(torch::Tensor roots, const std::vector<int64_t>& fanouts,
    torch::Tensor rowptr, torch::Tensor col, bool pin, uint32_t seed, bool pipelined, Knobs k,
    const bool* hot = nullptr) {
  res.hot = hot; res.pos.clear(); res.cold.clear();
  TORCH_CHECK(roots.device().is_cpu() && rowptr.device().is_cpu() && col.device().is_cpu(), "CPU arrays required");
  TORCH_CHECK(roots.scalar_type() == torch::kInt64 && rowptr.scalar_type() == torch::kInt64 &&
              col.scalar_type() == torch::kInt64, "int64 graph/roots required");
  TORCH_CHECK(roots.is_contiguous() && rowptr.is_contiguous() && col.is_contiguous(), "Contiguous arrays required");
  const auto rows = rowptr.numel();
  const auto rp = rowptr.data_ptr<int64_t>(); const auto cp = col.data_ptr<int64_t>();
  emap.begin(rows - 1);
  auto b = roots.data_ptr<int64_t>();
  // The plain reference path keeps its own per-call vector (A/B control).
  std::vector<int64_t> local_ids;
  std::vector<int64_t>& ids = pipelined ? s_ids : local_ids;
  ids.clear(); ids.reserve(roots.numel());
  for (int64_t i = 0; i < roots.numel(); ++i) {
    TORCH_CHECK(b[i] >= 0 && b[i] < rows - 1, "Root out of bounds");
    TORCH_CHECK(insert(b[i], ids) == i, "Training roots must be unique");
  }
  gen.seed(seed);
  const auto opt = rowptr.options();
  Adjs adjs;
  keyed_hop = 0;
  for (auto fanout : fanouts) {
    ++keyed_hop;
    const auto destinations = static_cast<int64_t>(ids.size());
    Hop h = pipelined ? mlp_hop(rp, cp, rows, ids, fanout, pin, opt, k) : ref_hop(rp, cp, rows, ids, fanout, pin, opt);
    adjs.emplace_back(std::move(h.row), std::move(h.col), std::move(h.eid),
                      std::make_pair(destinations, static_cast<int64_t>(ids.size())));
  }
  std::reverse(adjs.begin(), adjs.end());
  auto output = torch::empty({static_cast<int64_t>(ids.size()), 1}, roots.options().pinned_memory(pin));
  std::memcpy(output.data_ptr<int64_t>(), ids.data(), ids.size() * sizeof(int64_t));
  return {std::move(output), std::move(adjs)};
}

}  // namespace

// Same signature as the production extension: (roots, fanouts, rowptr, col, pin, flat, seed).
std::pair<torch::Tensor, Adjs> sample_ref(torch::Tensor roots, std::vector<int64_t> fanouts, torch::Tensor rowptr,
                                          torch::Tensor col, bool pin, bool flat, uint32_t seed) {
  TORCH_CHECK(flat, "flat layout only");
  return sample_impl(roots, fanouts, rowptr, col, pin, seed, false, {});
}
std::pair<torch::Tensor, Adjs> sample_mlp(torch::Tensor roots, std::vector<int64_t> fanouts, torch::Tensor rowptr,
                                          torch::Tensor col, bool pin, bool flat, uint32_t seed,
                                          int64_t pf_rows, int64_t chunk) {
  TORCH_CHECK(flat, "flat layout only");
  return sample_impl(roots, fanouts, rowptr, col, pin, seed, true, Knobs{pf_rows, chunk});
}

// Sampling with a selectable neighbour policy (see Knobs) + fused residency plan.
std::tuple<torch::Tensor, Adjs, torch::Tensor, torch::Tensor> sample_policy(
    torch::Tensor roots, std::vector<int64_t> fanouts, torch::Tensor rowptr, torch::Tensor col,
    bool pin, bool flat, uint32_t seed, torch::Tensor flag, int64_t pf_rows, int64_t chunk,
    int64_t policy, int64_t tau);

// Sampling + fused residency plan. Returns (ids, adjs, positions, cold_ids) where
// positions (pinned, n+1, last = cold count) and cold_ids equal the output of
// gnnlab/cold_compact.cpp plan(ids, flag) bit-for-bit.
std::tuple<torch::Tensor, Adjs, torch::Tensor, torch::Tensor> sample_supply(
    torch::Tensor roots, std::vector<int64_t> fanouts, torch::Tensor rowptr, torch::Tensor col,
    bool pin, bool flat, uint32_t seed, torch::Tensor flag, int64_t pf_rows, int64_t chunk) {
  TORCH_CHECK(flat, "flat layout only");
  TORCH_CHECK(flag.device().is_cpu() && flag.scalar_type() == torch::kBool && flag.is_contiguous() &&
              flag.numel() == rowptr.numel() - 1, "CPU bool residency flag over all nodes required");
  return sample_policy(roots, fanouts, rowptr, col, pin, flat, seed, flag, pf_rows, chunk, 0, 0);
}

std::tuple<torch::Tensor, Adjs, torch::Tensor, torch::Tensor> sample_policy(
    torch::Tensor roots, std::vector<int64_t> fanouts, torch::Tensor rowptr, torch::Tensor col,
    bool pin, bool flat, uint32_t seed, torch::Tensor flag, int64_t pf_rows, int64_t chunk,
    int64_t policy, int64_t tau) {
  TORCH_CHECK(flat, "flat layout only");
  TORCH_CHECK(flag.device().is_cpu() && flag.scalar_type() == torch::kBool && flag.is_contiguous() &&
              flag.numel() == rowptr.numel() - 1, "CPU bool residency flag over all nodes required");
  TORCH_CHECK(policy >= 0 && policy <= 2 && tau >= 0, "policy 0/1/2, tau >= 0");
  TORCH_CHECK(policy == 0 || chunk > 0, "window policies run on the pipelined hop");
  // chunk <= 0 selects the plain (non-pipelined) hop: M2 without M1, for ablation.
  auto out = sample_impl(roots, fanouts, rowptr, col, pin, seed, chunk > 0, Knobs{pf_rows, chunk, policy, tau},
                         flag.data_ptr<bool>());
  res.hot = nullptr;
  const auto n = static_cast<int64_t>(res.pos.size());
  TORCH_CHECK(n == out.first.numel(), "Residency plan must cover every sampled node");
  auto positions = torch::empty({n + 1}, rowptr.options().pinned_memory(true));
  std::memcpy(positions.data_ptr<int64_t>(), res.pos.data(), n * sizeof(int64_t));
  positions.data_ptr<int64_t>()[n] = static_cast<int64_t>(res.cold.size());
  auto cold_ids = torch::empty({static_cast<int64_t>(res.cold.size())}, rowptr.options());
  if (!res.cold.empty()) std::memcpy(cold_ids.data_ptr<int64_t>(), res.cold.data(), res.cold.size() * sizeof(int64_t));
  return {std::move(out.first), std::move(out.second), std::move(positions), std::move(cold_ids)};
}

// Cold-row gather with software prefetch of upcoming rows (same output as
// gnnlab/cold_parallel.cpp gather).
torch::Tensor gather_mlp(torch::Tensor raw, torch::Tensor ids, int64_t threads, int64_t distance) {
  TORCH_CHECK(raw.scalar_type() == torch::kFloat16 && ids.scalar_type() == torch::kInt64 &&
              raw.dim() == 2 && raw.is_contiguous() && ids.is_contiguous(), "FP16 rows / int64 ids");
  const auto width = raw.size(1), count = ids.numel(), rows = raw.size(0);
  const auto sel = ids.data_ptr<int64_t>();
  for (int64_t i = 0; i < count; ++i) TORCH_CHECK(sel[i] >= 0 && sel[i] < rows, "Cold ID out of bounds");
  auto output = torch::empty({count, width}, raw.options().pinned_memory(true));
  const auto src = raw.data_ptr<at::Half>(); auto dst = output.data_ptr<at::Half>();
  const int64_t bytes = width * static_cast<int64_t>(sizeof(at::Half));
  #pragma omp parallel for schedule(static) num_threads(threads) if (count >= 1024 && threads > 1)
  for (int64_t i = 0; i < count; ++i) {
    if (i + distance < count) {
      const char* p = reinterpret_cast<const char*>(src + sel[i + distance] * width);
      for (int64_t b = 0; b < bytes; b += 64) prefetch(p + b);
    }
    std::memcpy(dst + i * width, src + sel[i] * width, bytes);
  }
  return output;
}

// Static-shape packing for CUDA-Graph replay (training-side mechanism).
//
// Writes one sampled batch into a pinned *bucket* buffer of fixed capacity so
// the GPU step can be captured once per bucket. Per layer l (input -> output):
//   rowptr_l[cap_dst+1], col_l[cap_e]       CSR of A_l (dst x src)  (= sampled CSC)
//   trow_l[cap_src+1],   tcol_l[cap_e]      CSR of A_l^T (src x dst), counting sort
//   inv_in_l[cap_dst]  = 1/deg_in  (0 for ghost / isolated dst)      SAGE mean
//   in_norm_l[cap_dst] = max(deg_in,1)^-1/2,  out_norm_l[cap_src] = max(deg_out,1)^-1/2   GCN
// Ghost rows (beyond the real extent) have zero edges, so they contribute
// nothing; ghost root labels are -100. Ghost input ids point at `ghost_id`
// (a GPU-cached row, so the first-layer reader never touches cold storage).
// Returns false when the batch does not fit the bucket (caller falls back).
bool pack_bucket(torch::Tensor ids, torch::Tensor labels, const Adjs& adjs, std::vector<int64_t> cap_nodes,
                 std::vector<int64_t> cap_edges, int64_t ghost_id, std::vector<torch::Tensor> out,
                 bool derive = true) {
  // derive=false: copy only ids/labels/CSR (A); A^T and normalizers are then
  // derived on the GPU inside the step (adaptive work placement).
  // out layout: [ids, labels, positions] + per layer l: [rowptr, col, trow, tcol, inv_in, in_norm, out_norm]
  TORCH_CHECK(cap_nodes.size() == 4 && cap_edges.size() == 3 && out.size() == 3 + 7 * 3, "bucket layout");
  const auto n_in = ids.numel();
  if (n_in > cap_nodes[0]) return false;
  for (int l = 0; l < 3; ++l) {
    const auto& a = adjs[l];
    if (std::get<1>(a).numel() > cap_edges[l] || std::get<3>(a).first > cap_nodes[l + 1]) return false;
  }
  auto oid = out[0].data_ptr<int64_t>();
  std::memcpy(oid, ids.data_ptr<int64_t>(), n_in * sizeof(int64_t));
  std::fill(oid + n_in, oid + cap_nodes[0], ghost_id);
  auto olab = out[1].data_ptr<int64_t>(); const auto nl = labels.numel();
  std::memcpy(olab, labels.data_ptr<int64_t>(), nl * sizeof(int64_t));
  std::fill(olab + nl, olab + cap_nodes[3], int64_t(-100));
  for (int l = 0; l < 3; ++l) {
    const auto& a = adjs[l];
    const auto rp = std::get<0>(a).data_ptr<int64_t>(); const auto cp = std::get<1>(a).data_ptr<int64_t>();
    const auto nd = std::get<3>(a).first, ns = std::get<3>(a).second, ne = std::get<1>(a).numel();
    const auto cd = cap_nodes[l + 1], cs = cap_nodes[l], ce = cap_edges[l];
    auto orp = out[3 + 7 * l].data_ptr<int64_t>(); auto ocl = out[4 + 7 * l].data_ptr<int64_t>();
    auto trp = out[5 + 7 * l].data_ptr<int64_t>(); auto tcl = out[6 + 7 * l].data_ptr<int64_t>();
    auto inv = out[7 + 7 * l].data_ptr<float>(); auto inn = out[8 + 7 * l].data_ptr<float>();
    auto onn = out[9 + 7 * l].data_ptr<float>();
    std::memcpy(orp, rp, (nd + 1) * sizeof(int64_t));
    std::fill(orp + nd + 1, orp + cd + 1, ne);
    std::memcpy(ocl, cp, ne * sizeof(int64_t));
    std::fill(ocl + ne, ocl + ce, int64_t(0));  // beyond rowptr[cd] = ne: never read
    if (!derive) continue;
    // Layer 0 never needs A^T (no input gradient) and SAGE never needs the GCN
    // normalizers there; only GCN uses out_norm of layer 0 (source degrees).
    for (int64_t v = 0; v < cd; ++v) {
      const auto d = v < nd ? rp[v + 1] - rp[v] : 0;
      inv[v] = d > 0 ? 1.0f / static_cast<float>(d) : 0.0f;
      inn[v] = 1.0f / std::sqrt(static_cast<float>(d > 0 ? d : 1));
    }
    // Transpose by counting sort over source (stable in dst order, so each
    // A^T row lists its destinations ascending, matching a sorted CSR).
    std::fill(trp, trp + cs + 1, int64_t(0));
    for (int64_t e = 0; e < ne; ++e) ++trp[cp[e] + 1];
    for (int64_t u = 0; u < cs; ++u) {
      const auto d = trp[u + 1];
      onn[u] = 1.0f / std::sqrt(static_cast<float>(d > 0 ? d : 1));
      trp[u + 1] += trp[u];
    }
    (void)ns;
    if (l == 0) continue;  // A^T of the input layer is never read
    std::vector<int64_t> cursor(trp, trp + cs);
    for (int64_t v = 0; v < nd; ++v)
      for (int64_t e = rp[v]; e < rp[v + 1]; ++e) tcl[cursor[cp[e]]++] = v;
    std::fill(tcl + ne, tcl + ce, int64_t(0));
  }
  return true;
}

// gather_mlp into a caller-owned (pinned, preallocated) buffer: rows [0, n).
void gather_into(torch::Tensor raw, torch::Tensor ids, torch::Tensor out, int64_t threads, int64_t distance) {
  TORCH_CHECK(raw.scalar_type() == torch::kFloat16 && out.scalar_type() == torch::kFloat16 &&
              ids.scalar_type() == torch::kInt64 && raw.dim() == 2 && out.dim() == 2 &&
              raw.size(1) == out.size(1) && ids.numel() <= out.size(0) && raw.is_contiguous() &&
              out.is_contiguous() && ids.is_contiguous(), "gather_into shapes");
  const auto width = raw.size(1), count = ids.numel(), rows = raw.size(0);
  const auto sel = ids.data_ptr<int64_t>();
  for (int64_t i = 0; i < count; ++i) TORCH_CHECK(sel[i] >= 0 && sel[i] < rows, "Cold ID out of bounds");
  const auto src = raw.data_ptr<at::Half>(); auto dst = out.data_ptr<at::Half>();
  const int64_t bytes = width * static_cast<int64_t>(sizeof(at::Half));
  #pragma omp parallel for schedule(static) num_threads(threads) if (count >= 1024 && threads > 1)
  for (int64_t i = 0; i < count; ++i) {
    if (i + distance < count) {
      const char* p = reinterpret_cast<const char*>(src + sel[i + distance] * width);
      for (int64_t b = 0; b < bytes; b += 64) prefetch(p + b);
    }
    std::memcpy(dst + i * width, src + sel[i] * width, bytes);
  }
}

// Layout randomization for the cyclic-window policy: permute, in place and
// once, the neighbour order within every row of degree >= tau (Fisher-Yates
// with a per-row seeded RNG, rows in parallel). Averaged over the layout, a
// window at a uniform offset is then a uniformly random k-subset, i.e. simple
// random sampling; for one fixed layout every edge still has inclusion
// probability k/d, and which edges co-occur no longer follows the original
// (ID- or crawl-ordered) neighbour order. Rows below tau are left unchanged
// (they keep Floyd draws). Mutates `col` in place: pass a private copy.
// Returns elapsed seconds.
double shuffle_long_rows(torch::Tensor rowptr, torch::Tensor col, int64_t tau, uint64_t seed, int64_t threads) {
  TORCH_CHECK(rowptr.scalar_type() == torch::kInt64 && col.scalar_type() == torch::kInt64 &&
              rowptr.is_contiguous() && col.is_contiguous(), "int64 contiguous CSR");
  const auto rp = rowptr.data_ptr<int64_t>(); auto cp = col.data_ptr<int64_t>();
  const int64_t n = rowptr.numel() - 1;
  const auto t0 = std::chrono::steady_clock::now();
  #pragma omp parallel for schedule(dynamic, 4096) num_threads(threads)
  for (int64_t v = 0; v < n; ++v) {
    const int64_t b = rp[v], d = rp[v + 1] - b;
    if (d < tau || d < 2) continue;
    std::mt19937_64 r(seed ^ (0x9E3779B97F4A7C15ULL * static_cast<uint64_t>(v + 1)));
    for (int64_t i = d - 1; i > 0; --i) {
      const int64_t j = static_cast<int64_t>(r() % static_cast<uint64_t>(i + 1));
      std::swap(cp[b + i], cp[b + j]);
    }
  }
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

auto sample_keyed(torch::Tensor roots, std::vector<int64_t> fanouts, torch::Tensor rowptr,
                  torch::Tensor col, uint64_t seed, torch::Tensor flag) {
  keyed_mode = true; keyed_seed = seed;
  try {
    auto output = sample_supply(roots, fanouts, rowptr, col, true, true, 0, flag, 16, 32);
    keyed_mode = false; return output;
  } catch (...) { keyed_mode = false; throw; }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("sample_keyed", &sample_keyed, py::call_guard<py::gil_scoped_release>());
  m.def("shuffle_long_rows", &shuffle_long_rows, py::call_guard<py::gil_scoped_release>());
  m.def("gather_into", &gather_into, py::call_guard<py::gil_scoped_release>());
  m.def("pack_bucket", &pack_bucket, py::call_guard<py::gil_scoped_release>(),
        py::arg("ids"), py::arg("labels"), py::arg("adjs"), py::arg("cap_nodes"), py::arg("cap_edges"),
        py::arg("ghost_id"), py::arg("out"), py::arg("derive") = true);
  m.def("sample_supply", &sample_supply, py::call_guard<py::gil_scoped_release>());
  m.def("sample_policy", &sample_policy, py::call_guard<py::gil_scoped_release>());
  m.def("gather_mlp", &gather_mlp, py::call_guard<py::gil_scoped_release>());
  m.def("sample_ref", &sample_ref, py::call_guard<py::gil_scoped_release>());
  m.def("sample_mlp", &sample_mlp, py::call_guard<py::gil_scoped_release>(),
        py::arg("roots"), py::arg("fanouts"), py::arg("rowptr"), py::arg("col"), py::arg("pin"),
        py::arg("flat"), py::arg("seed"), py::arg("pf_rows") = 16, py::arg("chunk") = 32);
}
