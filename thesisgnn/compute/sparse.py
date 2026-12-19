"""Explicit sampled CSC/transpose execution with the native operation order."""
import torch


class Sum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, adjacency, transpose, values):
        ctx.transpose = transpose
        return torch.sparse.mm(adjacency, values)

    @staticmethod
    def backward(ctx, grad):
        return None, None, torch.sparse.mm(ctx.transpose, grad.contiguous())


def graph_tensors(row, col, ns, cpu=None):
    nd, edges = row.numel()-1, col.numel()
    if cpu is not None:
        tr, tc, din, dout = [x.cuda(non_blocking=True) for x in cpu]
    else:
        din = (row[1:]-row[:-1]).float()
        # Known output_size avoids the data-dependent shape synchronization.
        dest = torch.repeat_interleave(torch.arange(nd, device='cuda'),
                                      row[1:]-row[:-1], output_size=edges)
        order = torch.argsort(col, stable=True)
        dout = torch.zeros(ns, dtype=torch.float32, device='cuda')
        dout.scatter_add_(0, col, torch.ones(edges, device='cuda'))
        tr = torch.cat((torch.zeros(1, dtype=torch.int64, device='cuda'), dout.long().cumsum(0)))
        tc = dest[order]
    ones = torch.ones(edges, device='cuda')
    return dict(A=torch.sparse_csr_tensor(row, col, ones, size=(nd, ns)),
                At=torch.sparse_csr_tensor(tr, tc, ones, size=(ns, nd)),
                row=row, col=col, tr=tr, tc=tc, ns=ns, nd=nd,
                source_norm=dout.clamp(min=1).pow(-.5).view(-1, 1),
                target_norm=din.clamp(min=1).pow(-.5).view(-1, 1),
                inverse=din.clamp(min=1).reciprocal().view(-1, 1),
                degree=din.clamp(min=1).view(-1, 1))


class SparseModel(torch.nn.Module):
    def __init__(self, native, kind):
        super().__init__()
        self.native, self.kind = native, kind
        import dgl
        # MorphGL's DGL fork explicitly disables lin_before_mp in SAGEConv.
        # Using the official dimension rule changes the floating-point order
        # of the final 256 -> classes layer, despite algebraic equivalence.
        self.sage_project_before = not hasattr(dgl.sampling, 'sample_neighbors_with_cache')
        if kind not in ('sage', 'gcn') or native.dropout.p:
            raise ValueError('Three-layer sampled SAGE/GCN without dropout required')

    def tensors(self, graphs, h):
        from thesisgnn.compute.direct import Preaggregated
        direct = isinstance(h, Preaggregated)
        if not direct:
            h = h.float()
        for i, (layer, g) in enumerate(zip(self.native.layers, graphs)):
            if i == 0 and direct:
                if self.kind == 'gcn':
                    h = h.aggregate @ layer.weight
                    if layer.bias is not None:
                        h = h + layer.bias
                else:
                    h = layer.fc_self(h.self_features) + layer.fc_neigh(h.aggregate)
                    if getattr(layer, 'bias', None) is not None:
                        h = h + layer.bias
                h = self.native.activation(h)
                continue
            aggregate = lambda x: Sum.apply(g['A'], g['At'], x)
            if self.kind == 'gcn':
                x = h * g['source_norm']
                # Preserve DGL's dimension-dependent projection placement.
                if layer._in_feats > layer._out_feats:
                    x = aggregate(x @ layer.weight)
                else:
                    x = aggregate(x) @ layer.weight
                h = x * g['target_norm']
                if layer.bias is not None:
                    h = h + layer.bias
            else:
                before = self.sage_project_before and layer._in_src_feats > layer._out_feats
                neigh = aggregate(layer.fc_neigh(h) if before else h) / g['degree']
                if not before:
                    neigh = layer.fc_neigh(neigh)
                h = layer.fc_self(h[:g['nd']]) + neigh
                if getattr(layer, 'bias', None) is not None:
                    h = h + layer.bias
            if i < 2:
                h = self.native.activation(h)
        return torch.log_softmax(h, dim=-1)

    def forward(self, blocks, x):
        from thesisgnn.compute.direct import Preaggregated
        if isinstance(x, Preaggregated):
            first = self.native.layers[0]
            if self.kind == 'sage':
                h = first.fc_self(x.self_features) + first.fc_neigh(x.aggregate)
            else:
                h = x.aggregate @ first.weight
            if first.bias is not None:
                h = h + first.bias
            h = self.native.activation(h)
            # Retain the author's reduction and adjoint order after the raw,
            # parameter-free input layer. No need to transpose these blocks.
            for i in (1, 2):
                h = self.native.layers[i](blocks[i], h)
                if i < 2:
                    h = self.native.activation(h)
            return torch.log_softmax(h, dim=-1)
        return self.tensors([b._thesis_graph for b in blocks], x)
