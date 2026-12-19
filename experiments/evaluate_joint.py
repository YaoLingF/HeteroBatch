"""One common PA evaluator for the new joint system and every baseline."""
import argparse
import gc
import json
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from thesisgnn.utils.common import before_import, save, seed, make_model, tensor_sha, sha, affinity_main


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--model', choices=('sage','gcn','gat'), required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    items = json.loads(args.inputs.read_text())['checkpoints']
    before_import()
    from thesisgnn.utils.ffi import install
    install()
    from thesisgnn.utils.resource_lock import exclusive_resources
    data = cache = rt = None
    result = dict(status='waiting',model=args.model,rows=[])
    save(args.out,result)
    with exclusive_resources('joint-common-PA-quality'):
        try:
            import numpy as np
            import torch
            import dgl
            from thesisgnn.data.dataset import Dataset,HostRegistration
            from thesisgnn.data.registration import pin_graph_readonly
            from thesisgnn.supply.elastic import ElasticFeatureCache
            from thesisgnn.runtime.shared import Runtime
            from thesisgnn.scheduling.configuration import Configuration
            from thesisgnn.models.factory import load_canonical_state
            torch.set_num_threads(1)
            torch.set_num_interop_threads(1)
            seed(0)
            begin = time.monotonic()
            data = Dataset('ogbn-papers100M')
            data.prefault()
            data.owners.extend([pin_graph_readonly(data.graph),HostRegistration([data.x])])
            cache = ElasticFeatureCache.from_dataset(data,3.,2.,False)
            cache.resize(gib=3.)
            native,_ = make_model(args.model,data.width,data.classes,'ogbn-papers100M')
            valid = torch.from_numpy(np.load(data.path/'valid_idx.npy').copy()).long().pin_memory()
            assert valid.numel()==125265
            result.update(status='running',preparation_seconds=time.monotonic()-begin,
                validation_roots_sha256=tensor_sha(valid),sampling_epoch=1000,
                scope='One full official PA validation split after the requested training epochs; sampled W1 neighborhoods, native compute; not convergence/noninferiority')
            with torch.autograd.set_multithreading_enabled(False):
                for item in items:
                    checkpoint = Path(item['path'])
                    assert sha(checkpoint)==item['sha256']
                    load_canonical_state(native,torch.load(checkpoint,map_location='cpu'))
                    before = {k:tensor_sha(v) for k,v in native.state_dict().items()}
                    seed(0)
                    rt = Runtime(data.graph,cache.features,sample_workers=12,gpu_slots=3,
                        train_ahead=2,cold_allocation='locality',coupling_window=1,cache_mode='off',
                        pool_inputs=False,backend='native',model_kind=args.model)
                    rt.configure(Configuration())
                    rt.batch_offset=0
                    affinity_main()
                    dgl.utils.set_num_threads(1)
                    metrics = rt.evaluate(native,valid,epoch=1000)
                    prediction = torch.tensor(metrics.pop('predictions'),dtype=torch.int64)
                    assert metrics['nodes']==125265
                    assert before=={k:tensor_sha(v) for k,v in native.state_dict().items()}
                    result['rows'].append(dict(label=item['label'],checkpoint_sha256=item['sha256'],
                        prediction_sha256=tensor_sha(prediction),parameters_unchanged=True,**metrics))
                    rt.close()
                    rt=None
                    gc.collect()
                    save(args.out,result)
            result['status']='complete'
            save(args.out,result)
        except BaseException:
            result.update(status='failed',error=traceback.format_exc())
            save(args.out,result)
            raise
        finally:
            if rt is not None:rt.close()
            if cache is not None:cache.close()
            if data is not None:data.close()


if __name__=='__main__':main()
