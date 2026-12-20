"""Recompute all policy outcomes from the raw archive of real one-step decisions."""
from pathlib import Path
import numpy as np
import sys,json,zipfile,io,gzip,hashlib
from collections import defaultdict
S=Path(__file__).resolve().parents[1]
H=S.parent
R=Path(sys.argv[1]).resolve().parent/S.name
sys.path.insert(0,str(H.parent/'development'))
import evaluate as ev
base=ev.base
METHODS=['margin','entropy','forecast','instability','content','text_only','mix','anchor']
def load():
    labs=base.read(S/'labels.json');fams=base.read(S/'families.json')
    raw=(R/'raw.zip').read_bytes()
    cells=[];groups={};models={}
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        assert not z.testzip()
        meta=json.loads(z.read('meta.json'))
        assert not meta['failures'] and meta['seal']==base.read(R/'meta.json')['seal']
        for tag,f in sorted(fams.items()):
            v=json.loads(gzip.decompress(z.read(tag+'_trajectory')))
            assert v['seal']==meta['seal']
            r=v['data']['value'];assert r['calibration_count']==1728;d,l=r['depths']
            assert l==d+1 and set(r['tasks'])==set(labs)
            models[tag]=dict(family=f,depth=d,fit_ms=r['fit_ms'])
            for t,p in r['tasks'].items():
                ids=p['ids'];assert len(ids)==len(set(ids))==96 and set(ids)==set(labs[t])
                g=[labs[t][i]['group'] for i in ids];assert groups.setdefault(t,g)==g
                y=np.array([labs[t][i]['gold'] for i in ids])
                e=np.array(p['early']);late=np.array(p['late'])
                fix=(e!=y)&(late==y);harm=(e==y)&(late!=y)
                curves=[];mismatches=0
                assert len(p['runs'])==3
                for rep in p['runs']:
                    assert set(rep)==set(METHODS)
                    for m,q in rep.items():
                        assert np.array_equal(e,q['early'])
                        mismatches+=np.sum(late[q['order']]!=q['late'])
                    curves.append({m:base.make_curve(q,lambda i,v:y[i]==v,False) for m,q in rep.items()})
                a,b,sw=np.array(p['audit']).T
                assert np.isfinite(a+b+sw).all()
                cells.append(dict(task=t,tag=tag,family=f,ids=ids,runs=curves,
                    direct=np.array(p['direct'])==y,combined=np.array(p['combined'])==y,correct=e==y,fix=fix,harm=harm,changed=fix|harm,pfix=a,pharm=b,
                    forecasts=p["forecasts"],ranks={m: q['order'] for m,q in p['runs'][-1].items()},switch=sw,net=np.asarray(p['forecasts']['sign']),margin=np.array(p['confidence']),mismatch=int(mismatches),cache_error=p['cache_error']))
    assert len(cells)==352 and len(groups)==16
    assert len({k for ids in groups.values() for k in ids})==1536
    ev.CHOICES={k:None for k in groups}
    return cells,groups,models,meta
def auc(y,score):
    delta=score[y,None]-score[~y][None,:]
    if not delta.size:return None
    return float((delta>0).mean()+.5*(delta==0).mean())
def macro(arr):
    d=defaultdict(lambda:defaultdict(list))
    for c,v in arr:
        if v is not None:d[c['task']][c['family']].append(v)
    return float(np.mean([np.mean([np.mean(a) for a in f.values()]) for f in d.values()])) if d else None
def merge(cells,groups):
    by=defaultdict(list)
    for c in cells:by[c['tag'],c['task'][:-2]].append(c)
    new=[];g={}
    for (tag,t),pair in sorted(by.items()):
        rows=sorted(pair,key=lambda c:c['task'])
        assert len(rows)==4
        g[t]=sum([groups[c['task']] for c in rows],[])
        q=dict(tag=tag,family=rows[0]['family'],task=t)
        for k in ['fix','harm','changed','pfix','pharm','switch','net','margin']:
            q[k]=np.concatenate([r[k] for r in rows])
        q['forecasts']={k:np.concatenate([r['forecasts'][k] for r in rows]) for k in rows[0]['forecasts']}
        new.append(q)
    return new,g
