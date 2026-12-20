"""Secondary analyses of fixed outcomes and independent (earlier batch) profiling."""
import csv,json
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
portable=here.name=='scripts'
root=here.parent if portable else here
data=root/'data/fresh' if portable else root/'data/fresh'
out=root/'data/figures' if portable else root/'derived'
def write(name,header,rows):
 with (out/(name+'.csv')).open('w',newline='') as fp:
    w=csv.writer(fp);w.writerow(header.split());w.writerows(rows)
def tex(name,rows):
 (root/'tables'/(name+'.tex')).write_text(''.join(' & '.join(v)+r' \\'+'\n' for v in rows)+r'\bottomrule'+'\n')
def ci(a):return np.percentile(a,[2.5,97.5],axis=0)
def pm(x,y):return '$%+.3f\\,[%+.3f,%+.3f]$'%(x,*ci(y))
Z=np.load(data/'observations.npz',allow_pickle=False)
models=Z['models'].tolist()
tasks=np.array([v.rsplit('_',1)[0] for v in Z['tasks']])
groups=Z['family']
ranks=Z['ranks'][:,:,1]
t=Z['timings'][:,:,1].cumsum(-1)[...,1:]
lo,hi=t[...,0].max(-1),t[...,-1].min(-1)
B=np.clip(t[:,:,2,4],lo,hi);ok=lo<=hi
a,c,b=Z['correct'].astype(float).transpose(2,0,1,3)
w=np.clip((B[...,None,None]-t[...,:-1])/np.diff(t,axis=-1),0,1)
s=np.clip(w.sum(-1)[...,None]-ranks//8,0,1)
r=s*(b-a)[:,:,None,:]
delta=np.concatenate((r,np.stack([a-a,c-a,b-a],2)),2)
methods='RFR Top-1 Margin Forecast Mix DirectGain Early Direct Full'.split()
P=json.loads((data/'results.json').read_text())['main']['panels']
# Initial RFR accuracy in the earlier sample (Table 7); rebuilt independently by details.py.
import re,ast
tree=ast.parse((here/'make_figures.py').read_text())
names=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id',None)=='names')
initial={r.split(' & ')[0]:float(re.search(r'[0-9]+[.][0-9]+',r.split(' & ')[4])[0]) for r in (root/'tables/profiles.tex').read_text().splitlines() if ' & ' in r}
strong=np.array([initial[names[m]]>50 for m in models])
assert {m for m,x in zip(models,strong) if x}=={'ink','loopq','ouro','ouro26','think','think26'}
# Reuse the paired question draws from the main comparison.
blocks={};rng=np.random.default_rng(5709)
for task in sorted(set(tasks)):
 ix=np.flatnonzero(tasks==task)
 assert len(ix)==20 and list(Z['tasks'][ix])==sorted(Z['tasks'][ix])
 blocks[task]=np.stack([rng.multinomial(96,np.ones(96)/96,size=10000).astype(np.int8) for j in ix])
 rng.multinomial(20,np.ones(20)/20,size=10000)
def boot(X,ss):
 return sum((blocks[t].transpose(1,0,2).reshape(10000,-1).astype(float)@X[tasks==t].reshape(1920,-1))/96 for t in ss)
def weight(ss,inc):
 v=np.zeros_like(B)
 for task in ss:
    o=ok&(tasks==task)
    v+=o/o.sum(1,keepdims=True)
 return v*inc[:,None]/inc.sum()/len(ss)
def mean(v,x):return np.einsum('ij,ij...->...',v,x)
results=[];detail=[];profiles=[];quota=[];alt=[];strata=[]
for title,key,ss in [('Four tasks','A',['hellaswag','social','wino','mmlu']),('Cosmos QA','B1',['cosmos'])]:
 for label,mask,idx in [('All',np.ones(22,bool),key),('Higher',strong,None),('Other',~strong,None),('Reduced',~np.isin(groups,['ink','ouro']),key+'_without_ink_ouro')]:
    wt=weight(ss,mask)
    obs=100*mean(wt,delta.mean(-1))
    dra=boot(np.einsum('ij,ijmn->jnm',100*wt,delta),ss)
    ms=mean(wt,B); base=100*mean(wt,a.mean(-1))
    fix=100*mean(wt,np.maximum(delta,0).mean(-1));harm=fix-obs
    if idx:
        for i in [1,4,5,6,7,8]:
            g=P[idx]['gaps'][[None,'top1',0,0,'mix','gain_ridge','early','direct','full'][i]]
            assert np.allclose([obs[0]-obs[i],*ci(dra[:,0]-dra[:,i])],[g['pp'],*g['ci']],atol=1e-8,rtol=0),(label,i,obs[0]-obs[i],ci(dra[:,0]-dra[:,i]),g['pp'],g['ci'])
    for i,m in enumerate(methods):
        detail.append([title,label,mask.sum(),m,base+obs[i],fix[i],harm[i],ms if i<6 else mean(wt,Z['single'][:,:,1,i-6]),obs[0]-obs[i],*ci(dra[:,0]-dra[:,i])])
    print(title,label, 'RFR acc,ms',base+obs[0],ms,'RFR minus early/full/top/mix/gain/direct',obs[0]-obs[[6,8,1,4,5,7]])
    if title=='Four tasks' or label=='Higher':
        results.append([('Cosmos' if key=='B1' else 'Four'),label+' (%d)'%mask.sum(),f'{base+obs[0]:.2f}',*[pm(obs[0]-obs[i],dra[:,0]-dra[:,i]) for i in [6,8,1]]])
    if label=='Higher':
        strata.extend([[title,methods[i],f'{base+obs[i]:.3f}',f'{fix[i]:.3f}',f'{harm[i]:.3f}',f'{(ms if i<6 else mean(wt,Z["single"][:,:,1,i-6])):.2f}',pm(obs[0]-obs[i],dra[:,0]-dra[:,i]) if i else '---'] for i in [0,1,4,5,7]])
    if label!='All':continue
    for i in (0,1,4,5):
        prob=harm[i]/harm[7]
        assert 0<prob<1
        alt.append([title,methods[i],prob,harm[i],fix[i],fix[7]*prob,obs[i]-prob*obs[7]])
    print('Direct randomized at RFR damage',alt[-4])
    print('Inkling share',10000*mean(wt*(groups[:,None]=='ink'),delta[:,:,8].mean(-1))/obs[8])
 # Choose quotas solely from first five complete profiles, then freeze; evaluate 15 future batches.
 for q in [.5,.9]:
    stats=[]
    for task in ss:
        ix=np.flatnonzero(tasks==task);hist=t[:,ix[:5]]; test=t[:,ix[5:]]
        cap=np.median(hist[:,:,2,4],axis=1)
        j=np.maximum(0,(np.quantile(hist,q,axis=1)<=cap[:,None,None]).sum(-1)-1)
        k=8*j
        dur=np.take_along_axis(test,j[:,None,:,None],axis=-1)[...,0]
        acc=(a[:,ix[5:],None,:]+(ranks[:,ix[5:]]<k[:,None,:,None])*(b-a)[:,ix[5:],None,:]).mean(-1)
        stats.append(np.stack([100*acc, dur,np.broadcast_to(cap[:,None,None],dur.shape),100*(dur<=cap[:,None,None]), np.broadcast_to(k[:,None,:],dur.shape)],-1))
    avg=np.mean(stats,axis=(0,1,2))
    for i in range(6):
        x,y,h,e,k=avg[i]
        profiles.append([title,q,methods[i],k,x,y,h,e])
        if i in (0,1,4,5):quota.append([title,f'{q:g}',methods[i],f'{k:.2f}',f'{x:.3f}',f'{y:.2f}',f'{h:.2f}',f'{e:.1f}'])
    print(title,q,'RFR / Top-1',avg[:2])
write('subgroups','sample group models method accuracy_pct repair damage ms rfr_gap lo hi',detail)
write('prior_quota','sample quantile method slots accuracy_pct ms target_ms within_pct',profiles)
write('random_readout','sample router direct_probability damage repairs_router repairs_mixture delta_pp',alt)
tex('subgroups',results);tex('strong',strata);tex('prior_quota',quota)
