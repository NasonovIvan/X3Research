"""Descriptive analyses of saved observations. No fitted policy changes."""
import csv,json
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
root=here.parent if here.name=='scripts' else here
data=root/'data/fresh' if here.name=='scripts' else root/'data/fresh'
scale=root/'data/fresh/checkpoint_scale.csv' if here.name=='scripts' else root/'checkpoint_scale.csv'
out=root/'data/figures' if here.name=='scripts' else root/'derived'
out.mkdir(parents=True,exist_ok=True)
def write(file,fields,rows):
 with (out/file).open('w',newline='') as f:
    w=csv.writer(f); w.writerow(fields.split());w.writerows(rows)
def tex(name,rows):
 (root/'tables'/(name+'.tex')).write_text(''.join(' & '.join(x)+r' \\'+'\n' for x in rows)+r'\bottomrule'+'\n')
def q(x):return np.percentile(x,[2.5,97.5])
def ci(x,arr):return '$%+.3f\\,[%+.3f,%+.3f]$'%(x,*q(arr))
m=['RFR','Top-1','Margin','Forecast','Mix','DirectGain','Early','Direct','Full']
keys=['risk','top1','margin','forecast','mix','gain_ridge','early','direct','full']
z=np.load(data/'observations.npz',allow_pickle=False)
p=json.loads((data/'results.json').read_text())['main']['panels']
T=np.array([v.rsplit('_',1)[0] for v in z['tasks']])
models=z['models'].tolist()
a,c,b=z['correct'].astype(float).transpose(2,0,1,3)
curves=z['timings'][:,:,1].cumsum(-1)[...,1:]
lo=curves[...,0].max(-1);hi=curves[...,-1].min(-1); ok=lo<=hi
groups=z['ranks'][:,:,1]//8
def compute(k):
 B=np.clip(curves[:,:,2,k//8],lo,hi)
 j=np.minimum(7,np.maximum(0,(curves<=B[:,:,None,None]).sum(-1)-1))
 two=np.take_along_axis(curves,j[...,None]+[0,1],-1)
 w=np.clip((B[...,None]-two[...,0])/(two[...,1]-two[...,0]),0,1)
 mass=np.stack([1-w,w],-1)
 choices=np.clip((j+w)[...,None]-groups,0,1)
 delta=choices*(b-a)[:,:,None,:]
 delta=np.concatenate([delta,np.stack([a-a,c-a,b-a],2)],2)
 ms=np.concatenate([(mass*two).sum(-1),z['single'][:,:,1]],2)
 assert np.allclose(ms[ok,:6],B[ok,None])
 return delta,ms,choices.mean(-1),mass,two/B[:,:,None,None]-1
def taskweight(t):
 v=ok&(T==t)
 return v/v.sum(1,keepdims=True)
def avg(w,x):return np.einsum('ij,ij...->...',w/len(models),x)
delta,ms,steps,mass,excess=compute(32)
dh=np.stack([np.maximum(delta,0),np.maximum(-delta,0)],-1)
g=delta.mean(-1)*100
tasks=['hellaswag','social','wino','mmlu','cosmos']
panels=[('Four tasks','A',tasks[:4]),('Cosmos QA','B1',tasks[-1:])]
lines=[]; timing=[]; events=[];utility=[];curve=[];table=[];times=[];summ=[]
points={k:compute(k)[:3] for k in range(8,65,8)}
for name,key,ss in panels:
 wt=np.mean([taskweight(t) for t in ss],0)
 base=avg(wt,a.mean(-1))*100
 h=avg(wt,dh.mean(3))*100
 gain=h[:,0]-h[:,1]
 latency=avg(wt,ms)
 for i,method in enumerate(keys):
    ref=p[key]['methods'][method]
    assert abs(gain[i]+base-ref['accuracy'])<1e-8 and abs(ref['ms']-latency[i])<1e-8
    assert np.allclose(h[i],[ref['repairs'],ref['harms']])
 draws=np.zeros((10000,len(m),2));rng=np.random.default_rng(5709)
 # Weight supported checkpoint/task cells before resampling the same questions across methods.
 yy=np.einsum('ij,ijmnh->jnmh',wt/22,dh)*100/96
 for task in sorted(tasks):
    for jj in np.flatnonzero(T==task):
        zdraw=rng.multinomial(96,np.ones(96)/96,size=10000)
        if task in ss:draws+=(zdraw@yy[jj].reshape(96,-1)).reshape(draws.shape)
    rng.multinomial(20,np.ones(20)/20,size=10000)
 dg=draws[:,:,0]-draws[:,:,1]
 for i in [1,4,5,7,8]:
    assert np.allclose(q(dg[:,0]-dg[:,i]),p[key]['gaps'][keys[i]]['ci'],atol=1e-8,rtol=0)
 assert (dg[:,8]>0).all()
 ratio=100*gain[0]/gain[8]; rci=q(100*dg[:,0]/dg[:,8])
 saving=100*(1-latency[0]/latency[8])
 continued=100*avg(wt,steps)[0]
 print(name,'ratio',ratio,rci,'time saved',saving,'steps',continued,'base',base)
 summ.append([name,'%.2f'%continued,'%.3f'%gain[0],'%.3f'%gain[8],'$%.1f\\,[%.1f,%.1f]$'%(ratio,*rci),'%.2f'%saving])
 lines.append([name,continued,*gain[[0,8]],ratio,*rci,saving])
 for i in [1,4,5,7,8]:
    diffs=[draws[:,0,r]-draws[:,i,r] for r in (0,1)]+[dg[:,0]-dg[:,i]]
    for lab,x,y in zip(['Repairs','Damage','Net'],[*(h[0]-h[i]),gain[0]-gain[i]],diffs):
        events.append([name,m[i],lab,x*100,*(100*q(y))])
 for i in range(6):
    weights=wt[:,:,None,None]*mass/22
    rel=excess[:,:,i].ravel(); ww=weights[:,:,i].ravel()
    ix=np.argsort(rel); high=100*rel[ix[np.searchsorted(ww[ix].cumsum(),.95)]]
    rates=[100*ww[rel<=val].sum() for val in (0,.01,.02,.05)]
    assert abs(rates[0]/100-p[key]['methods'][keys[i]]['within'])<1e-6
    timing.append([name,m[i],*rates,high])
    if i in (0,1,4,5):times.append([name,m[i],*['%.2f'%x for x in rates+[high]]])
 for lam in [1,1.10,1.25,1.35,1.50,2]:
    u=h[:,0]-lam*h[:,1]; boot=draws[:,:,0]-lam*draws[:,:,1]
    row=[name,'%.2f'%lam,'$%+.3f$'%u[0]]
    for i in range(9):
        x=u[0]-u[i];ds=boot[:,0]-boot[:,i]
        utility.append([name,lam,m[i],u[i],x,*q(ds)])
        if i in (4,5,7):row.append(ci(x,ds))
    if lam in (1,1.10,1.35,1.5):table.append(row)
 for k,(d,t,frac) in points.items():
    for i in range(6):
        curve.append([name,m[i],k,avg(wt,t)[i],base+100*avg(wt,d.mean(-1))[i],100*avg(wt,frac)[i]])
 for i in [6,7,8]:curve.append([name,m[i],'',latency[i],base+gain[i],0 if i!=8 else 100])
write('retention.csv','sample continued_pct gain_pp full_gain_pp retained_pct low high saved_pct',lines)
write('2_budget.csv','sample method reference_k ms accuracy_pct continued_pct',curve)
write('3_events.csv','sample comparator event delta_per_10000 lower upper',events)
write('timing.csv','sample method within_pct within_1pct within_2pct within_5pct q95_overrun_pct',timing)
write('utility.csv','sample lambda method value RFR_minus low high',utility)
tex('utility',table);tex('adherence',times);tex('retention',summ)
sizes={r['model']:r for r in csv.DictReader(scale.open())}
setup={r['model']:sum(float(r[k]) for k in ('forward','setup','probe')) for r in csv.DictReader((data/'setup.csv').open())}
def rank(x):
 x=np.array(x)
 return np.array([np.sum(x<v)+.5*np.sum(x==v) for v in x])
def rho(x,y):return np.corrcoef(rank(x),rank(y))[0,1]
mat=np.stack([(taskweight(t)*(g[:,:,0]-g[:,:,1])).sum(1) for t in tasks],1)
mx=[];cost=[];assoc=[]
cis={r['slice'].split('/')[1]:json.loads(r['ci95']) for r in csv.DictReader((data/'models.csv').open()) if r['mode']=='main' and r['slice'].startswith('A/') and r['method']=='top1'}
for i,tag in enumerate(models):
 d=int(sizes[tag]['early_depth']); size=int(sizes[tag]['weight_bytes'])/1e9
 mx.append([tag,z['family'][i],d,size,*mat[i],mat[i,:4].mean(),*cis[tag]])
for name,key,ss in panels:
 wt=np.mean([taskweight(t) for t in ss],0)
 dif=(wt*(ms[:,:,8]-ms[:,:,0])).sum(1)
 y=(wt*(g[:,:,0]-g[:,:,1])).sum(1)
 assert np.allclose(y.mean(),p[key]['gaps']['top1']['pp'])
 for tag,v in zip(models,dif):
    cost.append([name,tag,setup[tag],v,int(np.ceil(setup[tag]/v)) if v>0 else 'never'])
 counts=[int(np.ceil(setup[t]/v)) for t,v in zip(models,dif) if v>0]
 print(name,'break-even',len(counts),np.percentile(counts,[0,25,50,75,100]),'mean ratio',sum(setup.values())/sum(dif))
 for col,what in [(2,'Exit depth'),(3,'Weight size')]:
    x=np.array([r[col] for r in mx])
    rs=[rho(x[z['family']!=f],y[z['family']!=f]) for f in set(z['family'])]
    assoc.append([name,what,rho(x,y),min(rs),max(rs)])
    print(assoc[-1])
write('4_matrix.csv','model family depth GB HellaSwag SocialIQa WinoGrande MMLU CosmosQA mean_four_pp low high',mx)
write('amortization.csv','sample model setup_ms saving_per_batch_ms breakeven_batches',cost)
write('association.csv','sample variable rho leave_one_group_min leave_one_group_max',assoc)
print('matrix endpoints',mat.min(),mat.max(),(mat>1e-8).sum(0))
