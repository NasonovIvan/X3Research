"""Portable CPU replay on frozen ranks. No item IDs, gold labels or text."""
from pathlib import Path
import numpy as np,csv,sys,json,hashlib
M=['RFR','SRR','Mix','DirectGain','Top-1','Early','Full']
SEEDS=[42,17,73,101,2026]
PANELS={'A':['hellaswag','social','wino','mmlu'],'B1':['cosmos']}
def write(path,rows):
 with path.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def run(root,draws=10000):
 report=json.loads((root/'frozen.json').read_text())
 assert hashlib.sha256((root/'frozen.npz').read_bytes()).hexdigest()==report['sha256']
 z=np.load(root/'frozen.npz');x=np.load(root/'observations.npz')
 assert z['seeds'].tolist()==SEEDS
 sr=z['ranks'];assert sr.shape==(5,22,100,96)
 assert np.array_equal(sr,(-z['scores']).argsort(axis=-1,kind='stable').argsort(axis=-1))
 models=x['models'];task=x['task'];family=x['family']
 base=x['ranks'];a=x['early'];b=x['late']
 assert base.shape==(22,100,4,96) and np.all(np.sort(base,-1)==np.arange(96))
 assert set(task)==set(sum(PANELS.values(),[])) and len(set(family))==7
 assert a.shape==b.shape==(22,100,96) and a.dtype==b.dtype==np.bool_
 benefit=b.astype('i1')-a.astype('i1')
 def policy(k,j):
  r=base.transpose(2,0,1,3)
  s=np.stack([r[0]<k,sr[j]<k,r[1]<k,r[2]<k,r[3]<k,np.zeros_like(a),np.ones_like(a)])
  assert np.all(s[:5].sum(-1)==k)
  delta=s*benefit[None]
  hit=np.where(s,b,a)
  assert np.array_equal(hit.astype('i1')-a,delta)
  return s,delta,hit
 sel,moves,hit=policy(32,0)
 contrast=(moves[[0,2]]-moves[1]).astype('f8')
 rng=np.random.default_rng(20261220);rg=np.random.default_rng(20261221)
 fam,gi=np.unique(family,return_inverse=True)
 mult=np.random.default_rng(20261222).multinomial(7,np.full(7,1/7),size=draws)[:,gi]
 boots={};packs={}
 for t in sum(PANELS.values(),[]):
  idx=np.flatnonzero(task==t);assert len(idx)==20
  h=contrast[:,:,idx,:].reshape(44,1920).T
  obs=np.empty((draws,44))
  for j in range(0,draws,250):
   n=min(draws-j,250)
   obs[j:j+n]=rng.multinomial(1920,np.full(1920,1/1920),size=n).astype(float)@h
  boots[t]=obs.reshape(draws,2,22)*(100/1920)
  counts=rg.multinomial(20,np.full(20,.05),size=draws)
  packs[t]=(counts@h.reshape(20,96,44).sum(1)).reshape(draws,2,22)*(100/1920)
 def ci(v):return np.percentile(v,[2.5,97.5]).tolist()
 def stats(shifts,correct):
  n=correct[0].size
  out={}
  for k,key in enumerate(M):
   g=shifts[k];r=int((g==1).sum());h=int((g==-1).sum());v=int(correct[k].sum())
   assert v-int(correct[5].sum())==r-h
   out[key]=dict(n=n,hits=v,accuracy=100*v/n,repairs=100*r/n,harms=100*h/n,net=100*(r-h)/n,n_repairs=r,n_harms=h)
  return out
 tables={key:[] for key in ['panels','tasks','models','groups','quotas','seeds','overlap','contrasts']}
 allm=np.ones(22,bool)
 def summarize(name,tt,mask,table):
  ix=np.flatnonzero(np.isin(task,tt));s=sel[:,mask][:,:,ix];u=moves[:,mask][:,:,ix]
  metric=stats(u,hit[:,mask][:,:,ix]);v=s[0];w=s[1]
  assert v.sum()==w.sum()
  overlap=dict(common=int((v&w).sum()),each=int(v.sum()),pct=100*float((v&w).sum()/v.sum()))
  for j,k in [(0,'RFR'),(1,'SRR')]:
   delta=u[j]*(v!=w)
   overlap.update({k+'_only_net':int(delta.sum()),k+'_only_repairs':int((delta==1).sum()),k+'_only_harms':int((delta==-1).sum())})
  assert overlap['RFR_only_net']-overlap['SRR_only_net']==metric['RFR']['hits']-metric['SRR']['hits']
  tables['overlap'].append(dict(slice=name,**overlap))
  bt=sum(boots[t][:,:,mask] for t in tt)/len(tt)
  pt=sum(packs[t][:,:,mask] for t in tt)/len(tt)
  weights=mult[:,mask];den=weights.sum(1);nz=den>0
  gaps={}
  for j,k in enumerate(['RFR','Mix']):
   diff=(u[2*j]-u[1]).sum((1,2))
   pp=float(diff.mean()*100/(len(ix)*96))
   assert abs(pp-(metric[k]['accuracy']-metric['SRR']['accuracy']))<1e-10
   g=dict(pp=pp,net_questions=int(diff.sum()),wins=int((diff>0).sum()),ties=int((diff==0).sum()),losses=int((diff<0).sum()),ci=ci(bt[:,j].mean(1)),batch_ci=ci(pt[:,j].mean(1)),joint_ci=ci((bt[:,j]*weights).sum(1)[nz]/den[nz]),joint_draws=int(nz.sum()))
   gaps[k]=g;tables['contrasts'].append(dict(slice=name,contrast=k+'-SRR',**g))
  for k,item in metric.items():
   tables[table].append(dict(slice=name,method=k,**item))
  return dict(methods=metric,gaps=gaps,overlap=overlap)
 out=dict(draws=draws,primary='A/RFR-SRR',seed=42,bootstrap_seeds=[20261220,20261221,20261222],k=32,slices={})
 for key,tt in PANELS.items():
  g=out['slices']
  g[key]=summarize(key,tt,allm,'panels')
  sub=~np.isin(family,['ink','ouro']);assert sub.sum()==17
  name=key+'/without_ink_ouro';g[name]=summarize(name,tt,sub,'panels')
  for t in tt:g[key+'/'+t]=summarize(key+'/'+t,[t],allm,'tasks')
  for dim,labels in [('models',models),('groups',family)]:
   for label in np.unique(labels):
    name=key+'/'+dim+'/'+label;g[name]=summarize(name,tt,labels==label,dim)
  ix=np.isin(task,tt)
  for what,grid in [('quotas',[(k,0) for k in range(0,65,8)]),('seeds',[(32,j) for j in range(5)])]:
   for k,j in grid:
    _,diff,hits=policy(k,j)
    stat=stats(diff[:,:,ix],hits[:,:,ix])
    if not k:assert np.all(hits[:5]==a)
    for method,vals in stat.items():
     tables[what].append(dict(panel=key,k=k,seed=SEEDS[j],method=method,**vals,minus_srr=vals['accuracy']-stat['SRR']['accuracy']))
 out['seeds']=tables['seeds'];out['quotas']=tables['quotas']
 for name,rows in tables.items():write(root/(name+'.csv'),rows)
 (root/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False))
 return out
if __name__=='__main__':run(Path(sys.argv[1] if len(sys.argv)>1 else '.'))
