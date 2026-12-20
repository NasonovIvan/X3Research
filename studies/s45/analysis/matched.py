"""Secondary paired discrimination using the same top-64 truncation for all policies."""
from collections import defaultdict
import json
import numpy as np
from report import R,METHODS,load

def analyze(cells,groups,caliper,B=3000):
    # Weights shared across all appearances of a question and its paired world.
    ids=sorted({i for g in groups.values() for i in g})
    rng=np.random.default_rng(4515)
    w={i:np.r_[1.,rng.exponential(size=B)] for i in ids}
    values=defaultdict(lambda:defaultdict(list))
    counts=defaultdict(int)
    support=set()
    for c in cells:
        f,h=np.where(c['fix'][:,None]&c['harm'][None,:])
        take=np.abs(c['margin'][f]-c['margin'][h])<=caliper
        f,h=f[take],h[take]
        if not len(f):continue
        support.add(c['tag']);counts['cells']+=1;counts['pairs']+=len(f)
        g=groups[c['task']]
        weights=np.stack([w[g[i]]*w[g[j]] for i,j in zip(f,h)],axis=1)
        ranks=np.zeros((96,len(METHODS)+2))
        for j,m in enumerate(METHODS):
            order=c['ranks'][m]
            assert len(set(order))==len(order)==64
            ranks[order,j]=np.arange(64,0,-1)
        ranks[:,-2]=c['margin'];ranks[:,-1]=c['net']
        d=ranks[f]-ranks[h]
        a=weights@((d>0)+.5*(d==0))/weights.sum(1,keepdims=True)
        values[c['task']][c['family']].append(a)
    if not values:return None
    s=np.mean([np.mean([np.mean(q,0) for q in t.values()],0) for t in values.values()],0)
    def summary(arr):
        return [float(arr[0]),*np.quantile(arr[1:],[.025,.975]).tolist()]
    return dict(models=len(support),tasks=len(values),**counts,
                discrimination={m:summary(s[:,j]) for j,m in enumerate(METHODS+['margin_full','hazard_full'])},
                versus={m:summary(s[:,6]-s[:,j]) for j,m in enumerate(METHODS[:-1])},
                full_delta=summary(s[:,-1]-s[:,-2]))
def main():
    cells,groups,_,_=load()
    result={str(k):analyze(cells,groups,k) for k in (1.,.05,.02)}
    (R/'matched.json').write_text(json.dumps(result,indent=2))
    print('within .05',result['0.05'])
if __name__=='__main__':main()
