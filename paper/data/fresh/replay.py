"""NumPy CPU replay. Run python replay.py [observations.npz] in a clean directory."""
from pathlib import Path
import numpy as np,json,csv,sys
M=['risk','top1','margin','forecast','mix','gain_ridge','early','direct','full']
def ci(x):return np.percentile(x,[2.5,97.5],axis=0).T.tolist()
def csvout(p,rows):
 with p.open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def analyze(file,draws=10000):
 d=file.parent
 with np.load(file,allow_pickle=False) as z:
  models=z['models'].tolist();family=z['family'];tasks=z['tasks'].tolist()
  pos=z['position'];a,c,b=z['correct'].astype(float).transpose(2,0,1,3)
  times=z['timings'];ranks=z['ranks'];other=z['single'];outside=z['outside'];setup=z['setup']
 n,p=a.shape[:2];shape=(n,p);T=np.array([t.rsplit('_',1)[0] for t in tasks])
 assert len(set(models))==n==22 and len(set(family))==7 and a.shape==(n,p,96)
 assert np.all(np.sort(ranks,axis=-1)==np.arange(96)) and np.isfinite(times).all() and times.min()>0
 panels={'A':['hellaswag','social','wino','mmlu'],'A1':['hellaswag','social','wino'],'A2':['mmlu'],'B1':['cosmos']} if 'cosmos' in T else {'C':['team']}
 taskset=sorted(set(T));assert sorted({s for v in panels.values() for s in v})==taskset
 results={};logs=[];tables={'tasks':[],'models':[],'groups':[]};timing=[]
 def compute(label,rep,k,fixed=False):
  component=times[:,:,rep];r=ranks[:,:,rep];cost=other[:,:,rep]
  curves=component.cumsum(-1)[...,1:]
  assert (np.diff(curves,axis=-1)>0).all()
  lo=curves[...,0].max(-1);hi=curves[...,-1].min(-1);ref=curves[:,:,2,k//8]
  ok=lo<=hi;budget=np.clip(ref,lo,hi)
  if fixed:ok[:]=True
  j=np.clip((curves<=budget[:,:,None,None]).sum(-1)-1,0,7)
  if fixed:j.fill(k//8)
  low=np.take_along_axis(curves,j[...,None],-1)[...,0]
  high=np.take_along_axis(curves,j[...,None]+1,-1)[...,0]
  w=np.clip((budget[...,None]-low)/(high-low),0.,1.)
  if fixed:w.fill(0.)
  quota=8*(j+w)
  ms=low+w*(high-low)
  if not fixed:assert np.allclose(ms[ok],budget[ok,None],atol=1e-8,rtol=0.)
  choice=np.clip((j+w)[...,None]-(r//8),0.,1.)
  assert np.allclose(choice.sum(-1),quota)
  change=choice*(b-a)[:,:,None,:]
  delta=np.concatenate([change,np.stack([a-a,c-a,b-a],2)],2)
  acc=a[:,:,None,:]+delta
  assert np.allclose(acc.mean(-1),a.mean(-1)[:,:,None]+np.maximum(delta,0).mean(-1)-np.maximum(-delta,0).mean(-1))
  diff=100*(acc[:,:,:1]-acc[:,:,1:])
  within=(low<=budget[...,None])*(1-w)+(high<=budget[...,None])*w
  met={'accuracy':100*acc.mean(-1),'repairs':100*np.maximum(delta,0).mean(-1),'harms':100*np.maximum(-delta,0).mean(-1),
       'quota':np.concatenate([quota,np.broadcast_to([0,0,96],(*shape,3))],2),
       'ms':np.concatenate([ms,cost],2),'within':np.concatenate([within,cost<=budget[...,None]],2)}
  if fixed:met.pop('within')
  met['outside_ab_pct']=np.broadcast_to(100*outside.mean(-1)[...,None],(*shape,9))*np.eye(9)[7]
  out=dict(supported=int(ok.sum()),total=n*p,shifted=int(((ref!=budget)&ok).sum()) if not fixed else None,panels={})
  if not fixed and ok.any():out['range_ms']=[float(budget[ok].min()),float(budget[ok].max())]
  for i,t in enumerate(models):
   for j0,s in enumerate(tasks):
    logs.append(dict(mode=label,model=t,batch=s,L=lo[i,j0],U=hi[i,j0],reference=ref[i,j0],budget=budget[i,j0] if ok[i,j0] and not fixed else '',reason=('fixed' if fixed else 'empty_intersection' if not ok[i,j0] else 'lower' if ref[i,j0]<lo[i,j0] else 'upper' if ref[i,j0]>hi[i,j0] else 'none')))
    if label in ('main','repeat1','repeat3'):
     for l,m in enumerate(M):
      row=dict(model=t,batch=s,repeat=rep+1,method=m,forward_ms='',rank_ms='',total_ms=met['ms'][i,j0,l] if ok[i,j0] or l>=6 else '',lower_k='',weight_high='')
      row.update({f'step{x+1}':'' for x in range(8)})
      if l<6:
       v=component[i,j0,l]
       row.update(forward_ms=v[0],rank_ms=v[1],lower_k=int(j[i,j0,l]*8) if ok[i,j0] else '',weight_high=w[i,j0,l] if ok[i,j0] else '')
       row.update({f'step{x+1}':v[x+2] for x in range(8)})
      timing.append(row)
  main=label=='main'
  rng=np.random.default_rng(5709)
  groups,gi=np.unique(family,return_inverse=True)
  gd=np.random.default_rng(5710).multinomial(len(groups),np.ones(len(groups))/len(groups),size=draws)[:,gi]
  bt={};pt={}
  if main or fixed:
   for s in taskset:
    ix=np.flatnonzero(T==s);valid=ok[:,ix]
    mat=np.zeros((draws,n,8))
    for h in ix:
     x=diff[:,h].reshape(n*8,96).T
     draw=rng.multinomial(96,np.ones(96)/96,size=draws)
     mat+=(draw.astype(float)@x).reshape(draws,n,8)*ok[:,h,None]
    bt[s]=mat/(96*np.maximum(1,valid.sum(1))[None,:,None])
    draw=rng.multinomial(len(ix),np.ones(len(ix))/len(ix),size=draws)
    den=draw@valid.T
    z=draw@(diff[:,ix].mean(-1)*valid[:,:,None]).transpose(1,0,2).reshape(len(ix),-1)
    pt[s]=z.reshape(draws,n,8)/np.where(den>0,den,np.nan)[:,:,None]
  def summarize(name,ss,keep,table=None):
   jj=np.isin(T,ss)
   I=keep.copy()
   weight=np.zeros(shape)
   for s in ss:
    valid=ok&(T==s)
    den=valid.sum(1)
    I&=den>0
    weight+=valid/np.maximum(den,1)[:,None]/len(ss)
   stats=dict(models=int(I.sum()),supported=int(ok[keep][:,jj].sum()),total=int(keep.sum()*jj.sum()),excluded_missing_task=[models[i] for i in np.flatnonzero(keep&~I)])
   if not I.any():return stats
   weight[~I]=0
   assert np.allclose(weight.sum(-1),I)
   val={k:(v*weight[...,None]).sum(1)[I] for k,v in met.items()}
   pooled=(I[:,None]&jj&ok)
   stats['methods']={m:dict(**{k:float(v[:,l].mean()) for k,v in val.items()},pooled_ms=float(met['ms'][pooled][:,l].mean()),pooled_quota=float(met['quota'][pooled][:,l].mean())) for l,m in enumerate(M)}
   stats['gaps']={}
   if bt:
    obs=sum(bt[s][:,I] for s in ss)/len(ss)
    qq=ci(obs.mean(1))
    mult=gd[:,I];den=mult.sum(1);nz=den>0
    joint=ci((obs*mult[...,None]).sum(1)[nz]/den[nz,None])
    packs=sum(pt[s][:,I] for s in ss)/len(ss)
    pk=packs.mean(1);pk=pk[np.isfinite(pk).all(1)]
    blocks=ci(pk) if len(pk) else [None]*8
    stats.update(joint_valid=int(nz.sum()),batch_valid=len(pk))
   for l,m in enumerate(M[1:],1):
    x=val['accuracy'][:,0]-val['accuracy'][:,l]
    row=dict(pp=float(x.mean()),median=float(np.median(x)),wins=int((x>1e-10).sum()),losses=int((x< -1e-10).sum()),ties=int((abs(x)<=1e-10).sum()))
    for k in ('repairs','harms','quota','ms'):row[k]=float((val[k][:,0]-val[k][:,l]).mean())
    if bt:row.update(ci=qq[l-1],joint=joint[l-1],batches=blocks[l-1])
    stats['gaps'][m]=row
   if table:
    for m in M:
     gap=stats['gaps'].get(m,{})
     tables[table].append(dict(mode=label,slice=name,method=m,models=stats['models'],supported=stats['supported'],total=stats['total'],**stats['methods'][m],risk_minus=gap.get('pp',0.),ci95=gap.get('ci'),wins=gap.get('wins'),losses=gap.get('losses'),ties=gap.get('ties')))
   return stats
  everyone=np.ones(n,bool)
  for name,ss in panels.items():
   out['panels'][name]=summarize(name,ss,everyone)
   if main or fixed:
    for tag,mask in [('without_ink',family!='ink'),('without_ink_ouro',~np.isin(family,['ink','ouro']))]:
     out['panels'][name+'_'+tag]=summarize(name,ss,mask)
    for i,t in enumerate(models):summarize(name+'/'+t,ss,np.arange(n)==i,'models')
    for f in groups:summarize(name+'/'+f,ss,family==f,'groups')
  if main or fixed:
   for s in taskset:out['panels'][s]=summarize(s,[s],everyone,'tasks')
  if main:
   out['absolute_all']={}
   for t,ss in {**panels,**{s:[s] for s in taskset}}.items():
    ii=np.isin(T,ss)
    out['absolute_all'][t]={m:{k:float(v[:,ii,l].mean()) for k,v in met.items() if k!='within'} for l,m in enumerate(M) if l>=6}
    out['absolute_all'][t]['events']=dict(repairs=int((b[:,ii]>a[:,ii]).sum()),harms=int((b[:,ii]<a[:,ii]).sum()))
   if 'cosmos' in T:
    for bit in (True,False):
     keep=(T=='cosmos')[:,None]&(pos==bit)
     count=(ok[:,:,None]&keep).sum((1,2))
     active=count>0
     if not active.any():continue
     value=(acc*(ok[:,:,None]&keep)[:,:,None,:]).sum((1,3))[active]/count[active,None]
     x=100*value.mean(0)
     out['B1_sensitive_'+str(bit)]=dict(n=int(keep.sum()),models=int(active.sum()),accuracy=dict(zip(M,x.tolist())),risk_minus_top1=float(x[0]-x[1]))
  return out
 for args in [('main',1,32),('k32',1,32,True),('repeat1',0,32),('repeat3',2,32),('margin16',1,16),('margin48',1,48)]:results[args[0]]=compute(*args)
 for k,rows in tables.items():
  if rows:csvout(d/(k+'.csv'),rows)
 csvout(d/'timing.csv',timing);csvout(d/'support.csv',logs)
 csvout(d/'setup.csv',[dict(model=m,forward=x[0],setup=x[1],probe=x[2],gain=x[3]) for m,x in zip(models,setup)])
 primary=results['main']['panels'].get('A',{}).get('gaps',{}).get('top1')
 result=dict(verified=True,models=n,primary=primary,bootstrap=draws,**results)
 (d/'results.json').write_text(json.dumps(result,allow_nan=False,indent=2))
 return result
if __name__=='__main__':analyze(Path(sys.argv[1] if len(sys.argv)>1 else Path(__file__).with_name('observations.npz')).resolve())
