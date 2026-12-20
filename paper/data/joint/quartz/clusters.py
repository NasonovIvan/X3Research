from pathlib import Path
import numpy as np,json
def run(a):
 with np.load(a/'observations.npz') as z:
  e,d,f=z['correct'].astype(float).transpose(2,0,1,3)
  rank=z['ranks'][:,:,1];cost=z['timings'][:,:,1].cumsum(-1)[...,1:]
  source=z['cluster'];train=z['public_train']
 lo=cost[...,0].max(-1);hi=cost[...,-1].min(-1)
 budget=np.clip(cost[:,:,2,4],lo,hi)
 j=np.clip((cost<=budget[:,:,None,None]).sum(-1)-1,0,7)
 at=lambda i:np.take_along_axis(cost,i[...,None],-1)[...,0]
 q=j+np.clip((budget[...,None]-at(j))/(at(j+1)-at(j)),0,1)
 report={};rng=np.random.default_rng(870112)
 for mode,p,valid in [('main',np.clip(q[...,None]-rank//8,0,1),lo<=hi),('k32',rank<32,np.ones_like(lo,bool))]:
  acc=np.concatenate([e[:,:,None,:]+p*(f-e)[:,:,None,:],np.stack([e,d,f],axis=2)],axis=2)
  for label,mask in [('all',np.ones_like(train)),('test_val',~train)]:
   w=valid[:,:,None]*mask
   active=w.any((1,2))
   if not active.any():continue
   w=w[active]/w[active].sum((1,2),keepdims=True)
   values=(acc[active]*w[:,:,None,:]).mean(0)*100
   pooled=values.sum((0,2));weight=w.mean(0)
   id=source.ravel();den=np.bincount(id,weight.ravel())
   v=np.stack([np.bincount(id,(values[:,0]-values[:,j]).ravel()) for j in range(1,9)],axis=1)
   # Resample whole sources across all checkpoints, frozen support weights.
   count=len(den);draw=rng.multinomial(count,np.ones(count)/count,size=10000)
   dist=(draw@v)/(draw@den)[:,None]
   report[mode+'_'+label]=dict(n=int(mask.sum()),clusters=len(np.unique(id[mask.ravel()])),methods=['risk','top1','margin','forecast','mix','gain_ridge','early','direct','full'],accuracy=pooled.tolist(),risk_minus= v.sum(0).tolist(),paired95=np.quantile(dist,[.025,.975],axis=0).T.tolist())
 (a/'clusters.json').write_text(json.dumps(report,indent=2,allow_nan=False))
if __name__=='__main__':run(Path(__file__).parent.resolve()/'analysis')
