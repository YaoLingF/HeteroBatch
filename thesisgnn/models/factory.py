"""Matched DGL/PyG models for sampled bipartite blocks.

PyG's ordinary GCNConv adds self-loops and assumes homogeneous normalization.
The adapter below expresses the author's sampled-block GraphConv formula using
native PyG MessagePassing and torch_sparse SpMM, retaining identical semantics.
"""
import sys
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F

def dgl_model(kind, in_dim, hidden, classes):
    from .blocks import BlockNetwork
    return BlockNetwork(kind, (in_dim, hidden, hidden, classes))


def pyg_model(kind, in_dim, hidden, classes):
    from torch_geometric.nn import SAGEConv, GATConv, MessagePassing
    from torch_sparse import matmul

    class SampledGCNConv(MessagePassing):
        def __init__(self, in_channels, out_channels):
            super().__init__(aggr="add")
            self.weight = nn.Parameter(torch.empty(in_channels, out_channels))
            self.bias = nn.Parameter(torch.zeros(out_channels))
            nn.init.xavier_uniform_(self.weight)

        def message_and_aggregate(self, adj_t, x):
            if isinstance(x, tuple):
                x = x[0]
            return matmul(adj_t, x, reduce="sum")

        def forward(self, x, adj_t, size):
            source_degree = adj_t.storage.colcount().clamp(min=1).to(x.dtype)
            target_degree = adj_t.storage.rowcount().clamp(min=1).to(x.dtype)
            h = x * source_degree.pow(-.5).unsqueeze(-1)
            before = self.weight.shape[0] > self.weight.shape[1]
            if before:
                h = h @ self.weight
            h = self.propagate(adj_t, x=(h, None), size=size)
            if not before:
                h = h @ self.weight
            return h * target_degree.pow(-.5).unsqueeze(-1) + self.bias

    class SampledPyG(nn.Module):
        def __init__(self):
            super().__init__()
            dims = [in_dim, hidden, hidden, classes]
            self.kind = kind
            layers = []
            for a, b in zip(dims[:-1], dims[1:]):
                if kind == "sage":
                    layers.append(SAGEConv(a, b, aggr="mean", normalize=False))
                elif kind == "gat":
                    layers.append(GATConv(a, b, heads=1, add_self_loops=False,
                                          dropout=0.0, bias=False, negative_slope=.2))
                elif kind == "gcn":
                    layers.append(SampledGCNConv(a, b))
                else:
                    raise ValueError(kind)
            self.layers = nn.ModuleList(layers)

        def forward(self, adjs, x):
            h = x.float()
            for i, (layer, adj) in enumerate(zip(self.layers, adjs)):
                adj_t, _, size = adj
                if self.kind == "gcn":
                    h = layer(h, adj_t, size)
                else:
                    h = layer((h, h[:size[1]]), adj_t, size=size)
                if i < 2:
                    h = F.relu(h)
                    if self.kind == "gat":
                        h = F.dropout(h, p=.5, training=self.training)
            return F.log_softmax(h, dim=-1)

    return SampledPyG()


def copy_dgl_to_pyg(dgl, pyg):
    modules = dgl.convs if pyg.kind == "gat" else dgl.layers
    with torch.no_grad():
        for source, target in zip(modules, pyg.layers):
            if pyg.kind == "sage":
                target.lin_l.weight.copy_(source.fc_neigh.weight)
                bias = source.fc_self.bias if source.fc_self.bias is not None else source.bias
                target.lin_l.bias.copy_(bias)
                target.lin_r.weight.copy_(source.fc_self.weight)
            elif pyg.kind == "gat":
                target.lin_src.weight.copy_(source.fc.weight)
                target.lin_dst.weight.copy_(source.fc.weight)
                target.att_src.copy_(source.attn_l)
                target.att_dst.copy_(source.attn_r)
            else:
                target.weight.copy_(source.weight)
                target.bias.copy_(source.bias)


def parameter_pairs(dgl, pyg):
    modules = dgl.convs if pyg.kind == "gat" else dgl.layers
    for i, (source, target) in enumerate(zip(modules, pyg.layers)):
        if pyg.kind == "sage":
            pairs = [(source.fc_neigh.weight, target.lin_l.weight),
                     (source.fc_self.weight, target.lin_r.weight),
                     (source.fc_self.bias if source.fc_self.bias is not None else source.bias, target.lin_l.bias)]
        elif pyg.kind == "gat":
            pairs = [(source.fc.weight, target.lin_src.weight),
                     (source.attn_l, target.att_src), (source.attn_r, target.att_dst)]
        else:
            pairs = [(source.weight, target.weight), (source.bias, target.bias)]
        for j, pair in enumerate(pairs):
            yield f"layer{i}.parameter{j}", pair


def load_canonical_state(model, state):
    """DGL 0.9 keeps SAGE bias separately; DGL 1.1 stores it in fc_self."""
    expected = model.state_dict()
    adapted = {}
    for name, value in state.items():
        if name in expected:
            adapted[name] = value
        elif name.endswith(".bias") and name[:-5] + ".fc_self.bias" in expected:
            adapted[name[:-5] + ".fc_self.bias"] = value
        elif name.endswith(".fc_self.bias") and name[:-13] + ".bias" in expected:
            adapted[name[:-13] + ".bias"] = value
        else:
            raise ValueError(f"Canonical parameter has no matching framework parameter: {name}")
    model.load_state_dict(adapted)
