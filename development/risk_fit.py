"""One global gate. Pilot on old MCQ panels only. Positive Platt slopes are shared by held-out group."""
from refit import F,dataset,np,json,rank
from pathlib import Path
import sys
R=Path(sys.argv[1]).resolve()
def fit_platt():
 data=sum([dataset(i) for i in [50,52,54,55]],[])
 params={}
 for hold in sorted(set(F.values())):
    sub=[(f['sign'][d!=0],d[d!=0]>0) for t,f,d in data if F[t]!=hold]
    p=np.concatenate([v[0] for v in sub]).clip(1e-6,1-1e-6)
    y=np.concatenate([v[1] for v in sub])
    x=np.stack([np.ones_like(p),np.log(p)-np.log(1-p)],1);b=np.array([0.,1.])
    for step in range(25):
        q=1/(1+np.exp(-np.clip(x@b,-30,30)))
        b+=np.linalg.solve(x.T@((q*(1-q))[:,None]*x)+np.eye(2)*1e-6,x.T@(y-q))
    assert b[1]>0
    params[hold]=b.tolist()
 return params
def pilot(n,params):
 from collections import defaultdict
 results=defaultdict(lambda:defaultdict(list))
 for t,f,y in dataset(n):
    a,b=params[F[t]];s=f['sign'].clip(1e-6,1-1e-6)
    p=1/(1+np.exp(-(a+b*(np.log(s)-np.log(1-s)))))
    mass=f['instability'];base=f['forecast'];u=mass*p;v=mass*(1-p)
    variants=dict(forecast=base,content=f['content'],mix=f['mix'],platt=u-v)
    for l in [1.05,1.10,1.20,1.35]:
        net=u-l*v
        variants['net'+str(l)]=net
        variants['rank'+str(l)]=rank(net)+rank(mass)
        variants['guard'+str(l)]=rank(net)+f['mix']
        variants['veto'+str(l)]=f['mix']-2*(net<0)
        variants['soft'+str(l)]=f['mix']-np.maximum(-net,0)/(mass.mean()+1e-8)
    def gain(x,n):return y[np.argsort(-x,kind='stable')[:n]].sum()*100/96
    for m,x in variants.items():results[m][t].append(np.mean([gain(x,k)-gain(base,32) for k in (24,28,32)]))
 return {m:np.array([np.mean(obj[t]) for t in sorted(F)]) for m,obj in results.items()}
def main():
 params=fit_platt()
 original=json.loads((R/'calibration.json').read_text())['platt_params']
 for k in params:assert np.allclose(original[k],params[k])
 a,b=[pilot(n,params) for n in (55,56)]
 out={}
 for m in a:
    v=[s for x in [a[m],b[m]] for s in [x.mean(),np.delete(x,sorted(F).index('ink')).mean()]]
    out[m]=dict(values=v,floor=min(v))
    print(m,' '.join('%.4f'%u for u in [*v,min(v)]))
 best=max(list(a)[4:],key=lambda m:out[m]['floor'])
 print('best guarded candidate',best)
 (R/'pilot.json').write_text(json.dumps(out,indent=2))
 heads=json.loads((R/'heads_refit.json').read_text())
 for k in params:heads['params'][k]['platt']=params[k]
 (R/'heads.json').write_text(json.dumps(heads,indent=2))
if __name__=='__main__':main()
