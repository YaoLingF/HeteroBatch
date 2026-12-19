"""Fused forward, original-DGL-order sparse backward. No top-level frameworks.

The caller must acquire and verify its resource lease and complete admission
before calling create_model(), create_types(), or extension(). This module is
an operator prototype, not a controller or a qualification receipt.
"""
import hashlib
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
_NATIVE = None
_TYPES = None
MODES = ("fused", "native")


def extension():
    from thesisgnn.kernels.build import extension as build
    return build('attention')


def create_types():
    """Return (AttentionFunction, FusedOrderGAT), loading frameworks lazily."""
    global _TYPES
    if _TYPES is not None:
        return _TYPES
    import torch
    import dgl
    import torch.nn.functional as functional
    from torch.autograd.function import once_differentiable
    from dgl.backend.pytorch import sparse
    from dgl.nn.functional import edge_softmax
    if torch.__version__.split("+")[0] != "2.0.1" or dgl.__version__ != "0.9":
        raise RuntimeError("Prototype requires the pinned Torch 2.0.1 / custom DGL 0.9 API")

    def validate(features, left, right, block, slope, mode):
        if mode not in MODES or not 0 < slope < 1:
            raise ValueError("Explicit fused/native mode and positive Leaky slope required")
        if not block.is_block or block._graph.number_of_etypes() != 1:
            raise ValueError("One-edge-type sampled bipartite DGLBlock required")
        ns, nd, edges = block.num_src_nodes(), block.num_dst_nodes(), block.num_edges()
        if (features.ndim != 3 or features.shape[0] != ns or features.shape[1] != 1 or
                not 1 <= features.shape[2] <= 256 or nd > ns or
                tuple(left.shape) != (ns, 1, 1) or tuple(right.shape) != (nd, 1, 1)):
            raise ValueError("FP32 projected single-head/destination-prefix shapes required")
        for tensor in (features, left, right):
            if (tensor.dtype != torch.float32 or tensor.device.type != "cuda" or
                    tensor.device != features.device or not tensor.is_contiguous()):
                raise ValueError("Same-device contiguous CUDA FP32 payload required")
        row, col, eids = block.adj_sparse("csc")
        if row.numel() != nd + 1 or col.numel() != edges or eids.numel() not in (0, edges):
            raise ValueError("Actual CSC/local EID extents differ")
        for tensor in (row, col, eids):
            if (tensor.dtype != torch.int64 or tensor.device != features.device or
                    tensor.ndim != 1 or not tensor.is_contiguous()):
                raise ValueError("Actual same-device contiguous int64 CSC/EIDs required")
        return row, col, eids, (ns, nd, edges)

    class FusedOrderAttention(torch.autograd.Function):
        @staticmethod
        def forward(ctx, features, left, right, block, slope, mode):
            slope = float(slope)
            row, col, eids, extents = validate(features, left, right, block, slope, mode)
            gidx = block._graph
            if mode == "fused":
                output, alpha, logits = extension().forward(
                    features, left, right, row, col, eids, slope)
            else:
                # Control arm: actual native edge_softmax, not a copied CUDA oracle.
                logits = sparse._gsddmm(gidx, "add", left, right, "u", "v")
                alpha = edge_softmax(block, functional.leaky_relu(logits, slope))
                output = sparse._gspmm(gidx, "mul", "sum", features, alpha)[0]
            ctx.save_for_backward(features, left, right, row, col, eids, alpha, logits)
            ctx.block = block
            ctx.gidx = gidx
            ctx.extents = extents
            ctx.slope = slope
            return output

        @staticmethod
        @once_differentiable
        def backward(ctx, gradient):
            features, left, right, row, col, eids, alpha, logits = ctx.saved_tensors
            block, gidx = ctx.block, ctx.gidx
            if (block._graph is not gidx or
                    (block.num_src_nodes(), block.num_dst_nodes(), block.num_edges()) != ctx.extents):
                raise RuntimeError("Saved block topology identity/extents changed")
            if (gradient.shape != (ctx.extents[1], 1, features.shape[2]) or
                    gradient.dtype != torch.float32 or gradient.device != features.device):
                raise ValueError("Same-device FP32 output-gradient shape required")
            gradient = gradient.contiguous()
            reverse = gidx.reverse()
            # Native GSpMM.backward for feature * attention, reduce=sum.
            grad_features = sparse._gspmm(reverse, "mul", "sum", gradient, alpha)[0]
            grad_alpha = sparse._gsddmm(gidx, "dot", features, gradient, "u", "v")
            # Native EdgeSoftmax.backward order: edge multiply, edge sum, edge
            # multiply, subtract. Do not substitute alpha*(dot - dot(G,Y)).
            sds = alpha * grad_alpha
            del grad_alpha
            accum = sparse._gspmm(gidx, "copy_rhs", "sum", None, sds)[0]
            alpha_accum = sparse._gsddmm(gidx, "mul", alpha, accum, "e", "v")
            grad_score = sds - alpha_accum
            del sds, alpha_accum, accum
            # Actual ATen LeakyReLU backward, including slope-at-zero behavior.
            grad_logits = torch.ops.aten.leaky_relu_backward(
                grad_score, logits, ctx.slope, False)
            del grad_score
            # Native GSDDMM.backward for source-score + destination-score.
            grad_left = sparse._gspmm(reverse, "copy_rhs", "sum", None, grad_logits)[0]
            grad_right = sparse._gspmm(gidx, "copy_rhs", "sum", None, grad_logits)[0]
            return grad_features, grad_left, grad_right, None, None, None

    class FusedOrderGAT(torch.nn.Module):
        def __init__(self, native_model, forward_mode="fused"):
            super().__init__()
            if forward_mode not in MODES or len(native_model.convs) != 3:
                raise ValueError("Explicit mode and original three-layer GAT required")
            for layer in native_model.convs:
                if (layer._num_heads != 1 or not hasattr(layer, "fc") or
                        layer.feat_drop.p != 0 or layer.attn_drop.p != 0 or
                        layer.res_fc is not None or layer.bias is not None or
                        layer.activation is not None or layer.fc.bias is not None):
                    raise ValueError("Original single-head/no internal dropout/bias/residual/activation required")
                if not 0 < layer.leaky_relu.negative_slope < 1:
                    raise ValueError("Positive Leaky slope below one required")
            self.native_model = native_model
            self.forward_mode = forward_mode
            self.training = native_model.training

        def attention(self, projected, left, right, block, slope):
            return FusedOrderAttention.apply(projected, left, right, block, slope, self.forward_mode)

        def node_scores(self, projected, layer, count):
            left = (projected * layer.attn_l).sum(dim=-1).unsqueeze(-1)
            right = (projected[:count] * layer.attn_r).sum(dim=-1).unsqueeze(-1)
            return left, right

        def forward(self, blocks, features):
            if len(blocks) != 3:
                raise ValueError("Exactly three original sampled blocks required")
            h = features.float()
            for i, (layer, block) in enumerate(zip(self.native_model.convs, blocks)):
                # Same FC and node attention reductions, with native (N,1,D)
                # shapes. Original node-gradient autograd remains outside us.
                h_src = layer.feat_drop(h)
                projected = layer.fc(h_src).view(-1, 1, layer._out_feats)
                count = block.num_dst_nodes()
                left, right = self.node_scores(projected, layer, count)
                h = self.attention(projected, left, right, block, layer.leaky_relu.negative_slope)
                if i != 2:
                    h = functional.relu(h)
                    # Inner native mode also propagates correctly if a caller
                    # binds this forward to native to preserve canonical names.
                    h = functional.dropout(h, p=0.5, training=self.native_model.training)
                    h = h.flatten(1)
                else:
                    h = h.mean(1)
            return torch.log_softmax(h, dim=-1)

    _TYPES = FusedOrderAttention, FusedOrderGAT
    return _TYPES


def create_model(native_model, forward_mode="fused"):
    """Wrap the original Parameters; no cloning, initialization, or mode reset."""
    return create_types()[1](native_model, forward_mode=forward_mode)
