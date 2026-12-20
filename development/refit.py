import sys
"""Family-disjoint direction predictors. No current questions or same-family checkpoints."""
from pathlib import Path
import numpy as np, importlib.util,json
R=Path(__file__).parent.resolve()
F=json.loads((R.parent/'studies/s56/families.json').read_text())
def dataset(n):
 spec=importlib.util.spec_from_file_location('r'+str(n),R.parent/f'studies/s{n}/analysis/report.py')
 m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 c=m.load()[0]
 return [(x['tag'],{k:np.array(v) for k,v in x['forecasts'].items()},x['fix'].astype(float)-x['harm']) for x in c]
def rank(x):return np.argsort(np.argsort(x,kind='stable'),kind='stable')/95.
def features(f):
 t=f['instability'].clip(1e-8,1)
 a=f['margin'];b=f['entropy'];c=f['forecast']/t;p=f['probe']*2-1;s=f['sign']*2-1
 u=rank(t)-.5
 return np.stack([np.ones_like(t),a,b,c,p,s,u,rank(s)-.5,rank(a)-.5,rank(c)-.5,t,c*u,p*u,a*c,a*p],1)
def model(data,held,zero=False):
 # An entire family is excluded, even when fitting the intercept. Empirical Bayes-like sqrt weighting.
 x=[];y=[];w=[]
 for tag,f,v in data:
    if F[tag]==held:continue
    ix=v!=0
    if ix.any():
        x.append(features(f)[ix]);y.extend(v[ix]>0);w.extend([F[tag]]*ix.sum())
 x=np.vstack(x);y=np.array(y).astype(float);w=np.asarray(w)
 z=np.array([1/(w==k).sum()**.5 for k in sorted(set(w))])
 weight=dict(zip(sorted(set(w)),z));wt=np.array([weight[k] for k in w]);wt/=wt.mean()
 keep=[0,1,2,8] if zero else list(range(x.shape[1]))
 x=x[:,keep];beta=np.zeros(len(keep));pen=np.diag([3]+[20]*(len(keep)-1))
 for _ in range(10):
    p=1/(1+np.exp(-x@beta));beta+=np.linalg.solve(x.T@((wt*p*(1-p))[:,None]*x)+pen,x.T@(wt*(y-p))-pen@beta)
 return beta.tolist()
def fit(data):
 return {g:dict(beta=model(data,g),zero=model(data,g,True),sources=sorted({k for k in F if F[k]!=g})) for g in sorted(set(F.values()))}
def pilot(data,test):
 par=fit(data)
 trials=[]
 for tag,f,v in test:
    c=par[F[tag]]
    x=features(f);t=f['instability'];s=x@c['beta'];h=x[:,[0,1,2,8]]@c['zero']
    a=f['content'];b=f['forecast']
    z=rank(a)+rank(t)
    scores=dict(content=a,forecast=b,mix=z,conf=f['margin'],inst=t,zero=h,logit=s,tanh=t*np.tanh(s/2),event=rank(s)+rank(t),ga=rank(s)+z,gb=rank(s)+rank(t)+rank(b),gc=rank(s)+rank(b)+rank(a)+rank(t),gd=rank(t)+rank(t*np.tanh(s/2)),ge=z+rank(b),gf=rank(a)+rank(b),gg=rank(s)+rank(a)+rank(b),gh=z+rank(s)+rank(t))
    def gain(x):return v[np.argsort(-x,kind='stable')[:32]].sum()*100/96
    trials.append((tag,{k:gain(y)-gain(b) for k,y in scores.items()}))
 for k in trials[0][1]:
    y=np.array([np.mean([s[k] for t,s in trials if t==tag]) for tag in sorted(F)])
    print(k,'%.3f %.3f'%(y.mean(),np.delete(y,sorted(F).index('ink')).mean()),int(sum(y>1e-8)),int(sum(y< -1e-8)))
if __name__=='__main__':
 train=sum([dataset(i) for i in [50,52,54]],[]);test=dataset(55)
 pilot(train,test)
 out=dict(family=F,params=fit(train+test))
 (Path(sys.argv[1])/'heads_refit.json').write_text(json.dumps(out,indent=2))
