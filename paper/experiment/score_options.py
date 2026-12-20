"""Score a new set of 22 paired trajectories, separate from the archived replay."""
import gzip,json,sys
from pathlib import Path
import numpy as np

def score(folder):
    root=Path(__file__).resolve().parent
    family=json.loads((root/'heads.json').read_text())['family']
    keys=json.loads((folder/'gold.json').read_text())
    models,batches=sorted(family),sorted(keys)
    assert (len(models),len(batches))==(22,100)
    times=np.empty((22,100,3,3,9))
    orders=np.empty((22,100,3,96),dtype=np.uint8)
    scores=np.empty(orders.shape,dtype=np.float32)
    setup=np.empty((22,2))
    hits=np.empty((22,100,2,96),dtype=bool)
    ids={}
    for i,tag in enumerate(models):
        with gzip.open(folder/(tag+'_trajectory.json.gz'),'rt') as f:
            x=json.load(f)
        assert x['tag']==tag and sorted(x['tasks'])==batches and x['calibration_count']==1728
        perf=x['setup_ms']
        setup[i]=[perf['calibration_forward']+perf['setup']+perf['probe'],perf['control_forward']+perf['control_setup']]
        if tag in ('ink','recsmol'):
            d=x['diagnostics']
            assert d['state_bare']['neq']==d['state_repeat']['neq']==0
            assert not any(v['out_of_tol'] for v in d['canonical_bare']+d['logits_bare'])
        for j,k in enumerate(batches):
            batch=x['tasks'][k]
            assert len(batch['ids'])==96 and set(batch['ids'])==set(keys[k])
            assert ids.setdefault(k,batch['ids'])==batch['ids']
            gold=np.array([keys[k][q]['gold'] for q in batch['ids']])
            assert len(batch['runs'])==3
            ref=batch['runs'][1]
            early,late=np.array(ref['early']),np.array(ref['cached'])
            hits[i,j]=[early==gold,late==gold]
            for rep,run in enumerate(batch['runs']):
                assert not run['errors'] and run['early']==ref['early']
                assert run['single']['full']['pred']==run['cached']==ref['cached']
                for m,method in enumerate(['risk','control','margin']):
                    if tag in ('ink','recsmol') and m<2:
                        c=run['checks']
                        assert c[method]['neq']==c[method]['order']==c[method]['swaps32']==0
                        assert c[method+'_states']['neq']==c[method+'_logits']['neq']==0
                    a=run['runs'][method]
                    order=np.asarray(a['order'])
                    s=np.asarray(a['score'],np.float32)
                    assert s.shape==(96,) and np.isfinite(s).all()
                    np.testing.assert_array_equal(order,np.argsort(-s,kind='stable'))
                    assert a['early']==ref['early'] and a['order']==ref['runs'][method]['order']
                    np.testing.assert_array_equal(late[order[:64]],a['late'])
                    times[i,j,rep,m]=[a['early_ms'],*a['chunk_ms']]
                    if rep==1:orders[i,j,m],scores[i,j,m]=order,s
    for v in (times,setup):assert np.isfinite(v).all() and (v>0).all()
    out=folder/'analysis'
    out.mkdir(exist_ok=True)
    np.savez_compressed(out/'observations.npz',models=models,tasks=batches,groups=[family[x] for x in models],
                       times=times,setup=setup,correct=hits,orders=orders,scores=scores)
    (out/'integrity.json').write_text(json.dumps(dict(within_run=True,local_replication=True)))
    return out

if __name__=='__main__':
    out=score(Path(sys.argv[1]))
    import subprocess
    script=Path(__file__).resolve().parents[1]/'data/options/analyze.py'
    subprocess.run([sys.executable,'-B',str(script),str(out)],check=True)
