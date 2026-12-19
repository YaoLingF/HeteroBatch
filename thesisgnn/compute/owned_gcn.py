"""Opt-in GCN normalization in a runtime-owned, single-consumer input buffer.

This preserves native normalization -> GEMM -> aggregation order. It does not
implement the IO-Aware algebraic rewrite. Callers must refill the input between
steps and keep its slot alive until backward completes; ordinary tensors fall
back to the original layer. Raw host features and the feature cache are untouched.
"""
import types
import torch
import dgl.function as fn


def grant(x):
    if x.requires_grad or x.dtype != torch.float32 or not x.is_cuda or x.ndim != 2 or not x.is_contiguous():
        raise ValueError('An owned contiguous CUDA FP32 input without input gradients is required')
    x._revision_owned_input = (x.data_ptr(), x._version, False)
    return x


def install(model):
    layer = model.layers[0]
    if layer._norm != 'both' or layer._in_feats <= layer._out_feats:
        raise ValueError('This candidate targets the matched first GCN layer only')
    original = layer.forward
    counters = dict(consumed=0, fallback=0)

    def forward(self, graph, feat, weight=None, edge_weight=None):
        token = getattr(feat, '_revision_owned_input', None)
        if token is None or not self.training or not torch.is_grad_enabled():
            counters['fallback'] += 1
            return original(graph, feat, weight=weight, edge_weight=edge_weight)
        if weight is not None or edge_weight is not None or feat.requires_grad:
            raise ValueError('Owned path does not support external weights, edge weights, or input gradients')
        if token != (feat.data_ptr(), feat._version, False):
            raise RuntimeError('Owned input was already consumed or changed before consumption')
        if not self._allow_zero_in_degree and (graph.in_degrees() == 0).any():
            raise ValueError('Native GraphConv requires nonzero in-degrees')
        with graph.local_scope():
            source_norm = graph.out_degrees().to(feat).clamp(min=1).pow(-.5).view(-1, 1)
            # No consumer needs the original packed input after this operation.
            # GEMM backward retains this very slot; retirement follows backward.
            feat.mul_(source_norm)
            feat._revision_owned_input = (feat.data_ptr(), feat._version, True)
            graph.srcdata['h'] = feat @ self.weight
            graph.update_all(fn.copy_u('h', 'm'), fn.sum('m', 'h'))
            result = graph.dstdata['h']
            target_norm = graph.in_degrees().to(feat).clamp(min=1).pow(-.5).view(-1, 1)
            result = result * target_norm
            if self.bias is not None:
                result = result + self.bias
            if self._activation is not None:
                result = self._activation(result)
        counters['consumed'] += 1
        return result

    layer.forward = types.MethodType(forward, layer)
    model.owned_input_counters = counters
    return model
