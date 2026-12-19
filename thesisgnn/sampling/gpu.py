"""GPU sampling adapters; optional reuse of MorphGL/DUCATI's exact cache API.

The custom backend is a reused baseline component, not a new sampling algorithm.
Adjacency storage is charged to the same total cache-content budget as features.
"""
import dgl
import torch

from thesisgnn.runtime.batch import JointFeatures


def build_adjacency_cache(data, adjacency_gib):
    if adjacency_gib<0:raise ValueError('Negative adjacency budget')
    cached = None
    actual = 0
    nodes = 0
    if adjacency_gib:
        if not hasattr(dgl.sampling,'sample_neighbors_with_cache'):
            raise ValueError('Adjacency caching requires the explicitly selected custom backend')
        budget = int(adjacency_gib*2**30)
        low, high = 0, data.n
        while low < high:
            middle = (low+high+1)//2
            if (int(data.row[middle])+middle+1)*8 <= budget: low = middle
            else: high = middle-1
        nodes = low
        cached = data.row[:nodes+1].cuda(),data.col[:int(data.row[nodes])].cuda()
        actual = sum(t.numel()*t.element_size() for t in cached)
    return cached,actual,nodes


def build_features(data, total_gib, adjacency_gib=0.):
    if adjacency_gib < 0 or adjacency_gib >= total_gib:
        raise ValueError('Adjacency must fit within the total cache budget')
    cached,actual,nodes=build_adjacency_cache(data,adjacency_gib)
    features = JointFeatures(data,total_gib-actual/2**30)
    features.adj_cache = cached
    features.description.update(total_content_budget_gib=total_gib,
        adjacency_cache_bytes=actual,adjacency_cache_nodes=nodes,
        content_bytes=features.description['content_bytes']+actual)
    return features


class GPUSampler:
    def __init__(self, graph, fanouts, cached=None):
        self.graph, self.fanouts, self.cached = graph,list(fanouts),cached
        if cached is None and hasattr(dgl.sampling,'sample_neighbors_with_cache'):
            # The custom library's ordinary sampler hardcodes stream 0. Its
            # cache-aware API honors DGL's thread-local stream, also with a
            # zero-length cache (one row-pointer sentinel).
            self.cached = torch.zeros(1,dtype=torch.int64,device='cuda'),torch.empty(0,dtype=torch.int64,device='cuda')
        self.sampler = dgl.dataloading.NeighborSampler(list(reversed(fanouts)),replace=False)

    def sample(self, roots):
        seeds = roots.cuda(non_blocking=True)
        if self.cached is None:
            return self.sampler.sample_blocks(self.graph,seeds)
        output, blocks = seeds,[]
        for fanout in self.fanouts:
            frontier = dgl.sampling.sample_neighbors_with_cache(self.graph,*self.cached,seeds,fanout,replace=False)
            block = dgl.to_block(frontier,seeds)
            seeds = block.srcdata[dgl.NID]; blocks.insert(0,block)
        return seeds,output,blocks
