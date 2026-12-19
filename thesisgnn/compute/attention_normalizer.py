"""Diagnostic candidate: fuse normalization, keep native weighted aggregation.

The normalization custom Function has only node scores as tensor inputs.
Projected-feature gradients remain a separate native GSpMM branch, as in
the original layer. Matching reduction order is a hypothesis to test, not
a claim of bitwise/quality equivalence or an already measured speedup.
"""
_TYPES=None


def create_types():
    global _TYPES
    if _TYPES is not None:return _TYPES
    import torch
    import dgl
    from torch.autograd.function import once_differentiable
    from dgl.backend.pytorch import sparse
    from thesisgnn.compute.attention import create_types as previous_types
    from thesisgnn.kernels.build import extension
    Base=previous_types()[1]

    class Normalize(torch.autograd.Function):
        @staticmethod
        def forward(ctx,left,right,block,slope):
            if not block.is_block or block._graph.number_of_etypes()!=1:raise ValueError('Single-type sampled block required')
            if left.shape!=(block.num_src_nodes(),1,1) or right.shape!=(block.num_dst_nodes(),1,1):raise ValueError('Wrong node score extents')
            row,col,eid=block.adj_sparse('csc')
            alpha,logits=extension('attention_normalizer').forward(left,right,row,col,eid,float(slope))
            ctx.save_for_backward(alpha,logits);ctx.block=block;ctx.gidx=block._graph;ctx.slope=float(slope)
            ctx.extents=(block.num_src_nodes(),block.num_dst_nodes(),block.num_edges())
            return alpha

        @staticmethod
        @once_differentiable
        def backward(ctx,gradient):
            alpha,logits=ctx.saved_tensors;block=ctx.block;g=ctx.gidx
            if block._graph is not g or (block.num_src_nodes(),block.num_dst_nodes(),block.num_edges())!=ctx.extents:
                raise RuntimeError('Saved graph topology changed')
            gradient=gradient.contiguous();sds=alpha*gradient
            accum=sparse._gspmm(g,'copy_rhs','sum',None,sds)[0]
            score=sds-sparse._gsddmm(g,'mul',alpha,accum,'e','v')
            raw=torch.ops.aten.leaky_relu_backward(score,logits,ctx.slope,False)
            left=sparse._gspmm(g.reverse(),'copy_rhs','sum',None,raw)[0]
            right=sparse._gspmm(g,'copy_rhs','sum',None,raw)[0]
            return left,right,None,None

    class Model(Base):
        def __init__(self,native):
            super().__init__(native,forward_mode='native');self.normalizer_invocations=0
        def node_scores(self,projected,layer,count):
            # Native GATConv creates this destination view before either
            # attention reduction. Autograd uses graph creation order when
            # scheduling the branches that accumulate into projected.
            # Whether preserving this boundary also preserves arithmetic is
            # checked by the paired trajectory, not assumed here.
            destination=projected[:count]
            left=(projected*layer.attn_l).sum(dim=-1).unsqueeze(-1)
            right=(destination*layer.attn_r).sum(dim=-1).unsqueeze(-1)
            return left,right
        def attention(self,projected,left,right,block,slope):
            self.normalizer_invocations+=1
            alpha=Normalize.apply(left,right,block,slope)
            # Public autograd operator; do not replace with raw _gspmm here.
            return dgl.ops.u_mul_e_sum(block,projected,alpha)

    _TYPES=Normalize,Model
    return _TYPES


def create_model(native):return create_types()[1](native)
