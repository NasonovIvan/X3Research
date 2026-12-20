"""Paired interpolation and family-weighted contrasts for the development panels."""
from collections import defaultdict
import numpy as np
import curve as base
N, K = base.N, base.K_FIXED
CHOICES = dict(sciq=4, piqa=2, csqa=5, openbook=4, chain=4, cycle=4)
TIMED_FIELDS = ("net", "accuracy_a", "accuracy_b", "early_delta", "selected_a", "selected_b",
                "fix", "spoil", "fixed_ms_a", "fixed_ms_b", "raw_fix_a", "raw_spoil_a", "raw_fix_b", "raw_spoil_b", "early_fix_a", "early_spoil_a", "early_fix_b", "early_spoil_b")
def flip(A,a,B,b):
    """Repair/spoil probabilities under the same uniform draw for two batch mixtures."""
    i,j=(int(v.n//base.CHUNK) for v in (a,b))
    p,q=(v.n/base.CHUNK-k for v,k in [(a,i),(b,j)])
    sections=sorted({0.,float(p),float(q),1.})
    dpos=np.zeros(len(A.early));dneg=np.zeros_like(dpos)
    for l,r in zip(sections,sections[1:]):
        centre=(l+r)/2
        diff=A.answers[i+int(centre<p)]-B.answers[j+int(centre<q)]
        dpos+=(r-l)*(diff>0)
        dneg+=(r-l)*(diff<0)
    assert np.allclose(dpos-dneg,a.answer-b.answer,atol=1e-10)
    return dpos,dneg

def aggregate(cells,boot,level,fields):
    if not cells:return None
    d=defaultdict(lambda:defaultdict(list))
    for b,v in cells:d[b['task']][b['family']].append(v)
    p=[];reps=[]
    for task,f in sorted(d.items()):
        avg=np.mean([np.mean(v,axis=0) for v in f.values()],axis=0)
        p.append(avg.mean(0));reps.append(boot.simulate(task,avg))
    point=np.mean(p,axis=0)
    a=(1-level)/2
    interval=np.quantile(np.mean(reps,axis=0),[a,1-a],axis=0)
    return dict(cells=len(cells),rows=sum(len(b['ids']) for b,_ in cells),tasks=len(d),
                values={k:dict(value=float(v),ci=interval[:,i].tolist())
                        for i,(k,v) in enumerate(zip(fields,point,strict=True))})

def breadth(x,n_tasks):
    s=[v for v in x.values() if v is not None and v['tasks']==n_tasks]
    d=[v['values']['net'] for v in s]
    return dict(total=len(x),observed=sum(v is not None for v in x.values()),complete=len(s),
       positive=sum(v['value']>1e-12 for v in d),negative=sum(v['value']<-1e-12 for v in d),
       ties=sum(abs(v['value'])<=1e-12 for v in d),positive_lower=sum(v['ci'][0]>1e-12 for v in d))

def timed_vector(curves, a, b, x, y):
    ca, cb = curves[a], curves[b]
    fix, spoil = flip(ca,x,cb,y)
    raw = curves["margin"].early
    return np.column_stack((x.answer-y.answer, x.answer, y.answer, ca.early-cb.early,
        np.full(N,x.n),np.full(N,y.n),fix,spoil,np.full(N,ca.times[K//base.CHUNK]),np.full(N,cb.times[K//base.CHUNK]),
        x.answer*(1-raw),(1-x.answer)*raw,y.answer*(1-raw),(1-y.answer)*raw,
        ca.early*(1-raw),(1-ca.early)*raw,cb.early*(1-raw),(1-cb.early)*raw))


def contrast(rows, a, b, boot, level, pool, scopes=True, leave_ink=False):
    selected = [(r,timed_vector(c,a,b,o[a],o[b])) for r,c,o in rows
                if all(o[m].status=="supported" for m in pool) and (not leave_ink or r["family"].casefold()!="ink")]
    full = aggregate(selected,boot,level,TIMED_FIELDS)
    output = dict(level=level,full=full,pool=sorted(pool))
    if scopes:
        breakdown = {dim:{k:aggregate([z for z in selected if z[0][dim]==k],boot,level,TIMED_FIELDS)
                   for k in sorted({r[dim] for r,_,_ in rows})} for dim in ("task","tag","family")}
        output.update(scopes=breakdown,breadth={k:breadth(breakdown[k],len(CHOICES)) for k in ("tag","family")})
    return output
