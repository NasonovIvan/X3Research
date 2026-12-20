"""Exploratory proper-score comparisons. Preserve all common question IDs."""
from evaluate56 import *
def platt(fam,tags,s):
 import sys
 sys.path.insert(0,str(S))
 from refit import dataset
 data=sum([dataset(i) for i in [50,52,54,55]],[])
 def logits(x):
    x=np.clip(x,1e-6,1-1e-6)
    return np.log(x)-np.log(1-x)
 out=np.zeros_like(s);raw={}
 for hold in sorted(set(fam.values())):
    sub=[(f['sign'][d!=0],d[d!=0]>0) for t,f,d in data if fam[t]!=hold]
    a=logits(np.concatenate([v[0] for v in sub]))
    y=np.concatenate([v[1] for v in sub])
    x=np.stack([np.ones_like(a),a],1);b=np.array([0.,1.])
    for step in range(25):
        q=1/(1+np.exp(-np.clip(x@b,-30,30)))
        b+=np.linalg.solve(x.T@((q*(1-q))[:,None]*x)+np.eye(2)*1e-6,x.T@(y-q))
    raw[hold]=b.tolist()
    for i,k in enumerate(tags):
        if fam[k]==hold:out[i]=1/(1+np.exp(-(b[0]+b[1]*logits(s[i]))))
 return out,raw
def main():
 c,g,models,_=load()
 tags=sorted(models);ts=sorted(g)
 fam={k:models[k]['family'] for k in tags}
 groups=sorted(set(fam.values()))
 rows={(x['tag'],x['task']):x for x in c}
 def matrix(f):
    return np.stack([np.concatenate([f(rows[t,k]) for k in ts]) for t in tags])
 y=matrix(lambda x:x['fix']).astype(float);w=matrix(lambda x:x['changed']).astype(float)
 def get(k):return matrix(lambda x:np.asarray(x['forecasts'][k]))
 p={'content':get('sign'),'cross':get('cross_sign'),'forecast':.5*(1+get('forecast')/get('instability').clip(1e-10)),'zero':get('zero_sign')}
 rng=np.random.default_rng(568)
 W=rng.exponential(size=(4000,len(ts)*96))
 gw=rng.multinomial(len(groups),np.ones(len(groups))/len(groups),size=len(W))@np.array([[fam[t]==a for t in tags] for a in groups])
 support=W@w.T
 changes=w.sum(1)
 p['platt'],params=platt(fam,tags,p['content'])
 out={'platt_params':params}
 for name in ['brier','logloss']:
    def loss(a):
        a=a.clip(1e-7,1-1e-7)
        return w*((a-y)**2 if name=='brier' else -y*np.log(a)-(1-y)*np.log(1-a))
    scores={k:loss(v) for k,v in p.items()}
    out[name+'_platt']=scores['platt'].sum()/w.sum()
    for left,k in [('cross','content'),('cross','forecast'),('cross','zero'),('cross','platt'),('platt','forecast'),('platt','content')]:
        diff=scores[left]-scores[k]
        b=W@diff.T;use=changes>0
        z=diff.sum(1)[use]/changes[use]
        v=b.sum(1)/support.sum(1)
        joint=(gw*b).sum(1)/(gw*support).sum(1).clip(1e-10)
        value=dict(delta=diff.sum()/w.sum(),ci95=ci(v),joint95=ci(joint),ci12=ci(v,12),equal=z.mean(),
             equal_ci=ci((b[:,use]/support[:,use]).mean(1)),counts=sign(z)['counts'])
        out[name+'_'+left+'_minus_'+k]=value
        if left=='platt':print(name,k,value)
 (R/'calibration.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
