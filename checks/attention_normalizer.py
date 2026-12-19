"""Localize GAT errors: normalizer, aggregation and backward-branch boundary.

Small static CUDA blocks are correctness diagnostics, never throughput or
convergence evidence. A/A native noise is retained beside three adaptations.
"""
import argparse
import copy
import json
from pathlib import Path
import sys
import traceback

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from thesisgnn.utils.common import before_import,seed,save


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    before_import()
    from thesisgnn.utils.ffi import install
    install()
    from thesisgnn.utils.resource_lock import exclusive_resources
    result=dict(status='waiting',scope='Synthetic operator and48step CUDA diagnostics only',cases=[],arms=[])
    save(a.out,result)
    with exclusive_resources('GAT-normalizer-numerical-diagnosis'):
        import torch
        import dgl
        import torch.nn.functional as F
        from dgl.backend.pytorch import sparse
        from dgl.nn.functional import edge_softmax
        from thesisgnn.models.factory import dgl_model
        from thesisgnn.compute.attention import create_model
        from thesisgnn.compute.attention_normalizer import create_types,create_model as normalizer_model
        from thesisgnn.kernels.build import extension
        torch.set_num_threads(1);torch.set_num_interop_threads(1);seed(321)
        extension('attention_normalizer');extension('attention')
        Normalize=create_types()[0]
        def block(ns,degrees,permute=False):
            degrees=torch.as_tensor(degrees,dtype=torch.long)
            dst=torch.arange(degrees.numel()).repeat_interleave(degrees)
            src=(dst*17+torch.arange(dst.numel())*31)%ns
            row=torch.cat((torch.zeros(1,dtype=torch.long),degrees.cumsum(0)))
            eid=torch.randperm(src.numel(),generator=torch.Generator().manual_seed(118)) if permute else torch.arange(src.numel())
            # The pinned customDGL's trusted create_block accepts CSC only.
            # A permuted EID array exercises nonidentity edge storage without
            # relying on its disabled COO conversion/inference path.
            return dgl.create_block(('csc',tuple(t.cuda() for t in (row,src,eid))),
                num_src_nodes=ns,num_dst_nodes=degrees.numel())
        def comparison(left,right):
            delta=(left-right).abs()
            return dict(max_abs=float(delta.max()) if delta.numel() else 0.,
                relative_l2=float(torch.linalg.vector_norm(delta)/torch.linalg.vector_norm(left).clamp_min(1e-12)),
                outside_1e5=int((delta>1e-5+1e-5*left.abs()).sum()),elements=delta.numel(),
                bitexact=bool(torch.equal(left,right)))
        result['status']='running';save(a.out,result)
        with torch.autograd.set_multithreading_enabled(False):
            for case in range(3):
                g=block(512,[0,1,5,15,31,32,33,67]*8,permute=bool(case%2))
                generator=torch.Generator().manual_seed(971+case)
                l=(torch.randn(512,1,1,generator=generator)*(20 if case==2 else 1)).cuda()
                r=(torch.randn(64,1,1,generator=generator)*(20 if case==2 else 1)).cuda()
                l[:8]=0;r[:8]=0
                upstream=torch.randn(g.num_edges(),1,1,generator=generator).cuda()
                values=[]
                for adapted in (False,True):
                    left=l.clone().requires_grad_();right=r.clone().requires_grad_()
                    # The reference must retain native autograd. Raw _gsddmm
                    # is correct only inside a custom forward with its own
                    # backward, not as a differentiable operator oracle.
                    alpha=Normalize.apply(left,right,g,.2) if adapted else edge_softmax(g,F.leaky_relu(
                        dgl.ops.u_add_v(g,left,right),.2))
                    (alpha*upstream).sum().backward()
                    assert torch.isfinite(alpha).all() and torch.isfinite(left.grad).all() and torch.isfinite(right.grad).all()
                    values.append((alpha.detach(),left.grad.detach(),right.grad.detach()))
                metrics={name:comparison(x,y) for name,x,y in zip(('alpha','grad_left','grad_right'),*values)}
                assert metrics['alpha']['max_abs']<1e-3,'Normalizer has a functional error'
                sentinels=[]
                if not case%2:
                    row,col,_=g.adj_sparse('csc')
                    for device in ('cpu','cuda'):
                        implicit,_=extension('attention_normalizer').forward(l,r,row,col,torch.empty(0,dtype=torch.long,device=device),.2)
                        error=comparison(values[1][0],implicit)
                        assert error['max_abs']<1e-5
                        sentinels.append(dict(empty_eid_device=device,comparison=error))
                result['cases'].append(dict(case=case,explicit_permuted_eids=bool(case%2),
                    implicit_eid_sentinels=sentinels,degrees=[0,1,5,15,31,32,33,67],metrics=metrics))
                save(a.out,result)
            blocks=[block(4096,[15]*1024),block(1024,[10]*256),block(256,[5]*32)]
            x=torch.randn(4096,32,device='cuda');labels=torch.arange(32,device='cuda')%7
            native=dgl_model('gat',32,64,7).cuda();initial=copy.deepcopy(native.state_dict());reference=[]
            for name in ('native-A','native-B','wrapped-native','full-fused','normalizer-native-aggregation'):
                native.load_state_dict(initial);native.train();seed(881)
                model=native if name.startswith('native-') else create_model(native,'native' if name=='wrapped-native' else 'fused') if name!='normalizer-native-aggregation' else normalizer_model(native)
                optimizer=torch.optim.Adam(native.parameters(),lr=.003);steps=[];first_crossing=None
                for step in range(48):
                    optimizer.zero_grad(set_to_none=True);output=model(blocks,x);loss=F.nll_loss(output,labels);loss.backward()
                    gradients=torch.cat([p.grad.detach().flatten() for p in native.parameters()]).cpu()
                    optimizer.step();parameters=torch.cat([p.detach().flatten() for p in native.parameters()]).cpu()
                    current=dict(loss=float(loss.detach()),output=output.detach().cpu(),gradients=gradients,parameters=parameters)
                    if name=='native-A':reference.append(current)
                    target=reference[step]
                    if first_crossing is None:
                        tolerance=1e-5+1e-5*target['parameters'].abs()
                        crossed=(parameters-target['parameters']).abs()>tolerance
                        if crossed.any():
                            position=int(crossed.nonzero()[0]);offset=0
                            for parameter_name,payload in native.named_parameters():
                                if position<offset+payload.numel():
                                    local=position-offset;state=optimizer.state[payload]
                                    first_crossing=dict(step=step,parameter=parameter_name,flat_index=local,
                                        native_parameter=float(target['parameters'][position]),
                                        candidate_parameter=float(parameters[position]),
                                        tolerance=float(tolerance[position]),
                                        native_gradient=float(target['gradients'][position]),
                                        candidate_gradient=float(gradients[position]),
                                        candidate_exp_avg=float(state['exp_avg'].flatten()[local]),
                                        candidate_exp_avg_sq=float(state['exp_avg_sq'].flatten()[local]),
                                        adam_epsilon=optimizer.param_groups[0]['eps'])
                                    break
                                offset+=payload.numel()
                    steps.append(dict(step=step,loss=current['loss'],loss_abs=abs(current['loss']-target['loss']),
                        output=comparison(target['output'],current['output']),
                        gradients=comparison(target['gradients'],gradients),parameters=comparison(target['parameters'],parameters)))
                row=dict(name=name,steps=steps,max_loss_abs=max(s['loss_abs'] for s in steps),
                    first_parameter_outside_1e5=next((s['step'] for s in steps if s['parameters']['outside_1e5']),None),
                    final_parameters=steps[-1]['parameters'],
                    all_parameter_steps_bitexact=all(s['parameters']['bitexact'] for s in steps),
                    first_parameter_crossing_detail=first_crossing)
                result['arms'].append(row);save(a.out,result)
                print(json.dumps({k:v for k,v in row.items() if k!='steps'}),flush=True)
        result.update(status='complete',within_1e5_local_normalizer=all(
            m['outside_1e5']==0 for c in result['cases'] for m in c['metrics'].values()),
            per_batch_sync_is_diagnostic_only=True,no_performance_or_convergence_acceptance=True)
        save(a.out,result)


if __name__=='__main__':
    try:main()
    except BaseException:
        if '--out' in sys.argv:
            path=Path(sys.argv[sys.argv.index('--out')+1])
            prior=json.loads(path.read_text()) if path.exists() else {}
            prior.update(status='failed',error=traceback.format_exc());save(path,prior)
        raise
