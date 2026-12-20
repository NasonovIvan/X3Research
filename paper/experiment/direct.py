"""Standalone NumPy analysis. Metrics per 100 questions. No alpha fitting on a held-out fold."""
from pathlib import Path
import numpy as np,json,csv
def calc(out,draws=10000):
 with np.load(out/'direct.npz',allow_pickle=False) as arr:
  z,v,y,ref,times,ranks,corr,tasks=[arr[k] for k in ('z','v','y','reference','timings','ranks','correct','tasks')]
 assert not (z.argmax(-1)!=ref[...,0]).any() and not ((z+v).argmax(-1)!=ref[...,1]).any()
 a,c,b=corr.astype(float).transpose(2,0,1,3)
 alpha=np.arange(21)/20
 assert (a==(ref[...,0]==y)).all() and (c==(ref[...,1]==y)).all()
 task=np.array([k.rsplit('_',1)[0] for k in tasks]);fold=np.array([int(k.rsplit('_',1)[1])%5 for k in tasks])
 def metrics(x):
  return 100*np.stack([x.mean(-1),np.maximum(0,x-a).mean(-1),np.maximum(0,a-x).mean(-1)],-1)
 curves=np.stack([metrics(((z+np.float32(u)*v).argmax(-1)==y).astype(float)) for u in alpha],2)
 costs=times[:,:,1].cumsum(-1)[...,1:]
 lo=costs[...,0].max(-1);hi=costs[...,-1].min(-1)
 budget=np.clip(costs[:,:,2,4],lo,hi)
 cost=costs[:,:,0];r=ranks[:,:,1,0]
 j=np.clip((cost<=budget[...,None]).sum(-1)-1,0,7)
 at=lambda idx:np.take_along_axis(cost,idx[...,None],-1)[...,0]
 q=j+np.clip((budget-at(j))/(at(j+1)-at(j)),0,1)
 report={};table=[];rng=np.random.default_rng(861218)
 for mode,choice,ok in [('time',np.clip(q[...,None]-r//8,0,1),lo<=hi),('k32',r<32,np.ones_like(lo,bool))]:
  risk=metrics(a+choice*(b-a))
  for panel,which in [('A',task!='cosmos'),('B1',task=='cosmos')]:
   def weights(sel):
    ws=np.zeros_like(lo)
    for k in sorted(set(task[which])):
     valid=ok&(task==k)&sel
     assert valid.any(1).all()
     ws+=valid/valid.sum(1,keepdims=True)
    return ws/ws.sum()
   def pool(x,sel=which):return np.einsum('ij,ij...->...',weights(sel),x)
   grid=pool(curves);target=pool(risk);pred=np.zeros_like(risk);chosen=[]
   for f in range(5):
    train=which&(fold!=f);test=which&(fold==f)
    g=pool(curves,train);limit=pool(risk,train)[2]
    ix=int(np.argmax(np.where(g[:,2]<=limit+1e-10,g[:,0],-np.inf)))
    chosen.append(float(alpha[ix]));pred[:,test]=curves[:,test,ix]
   def compare(x):
    delta=risk-x
    draws_delta=np.zeros((draws,3));ks=sorted(set(task[which]))
    for k in ks:
     ii=np.flatnonzero(task==k);w=rng.multinomial(len(ii),np.ones(len(ii))/len(ii),size=draws)
     den=w@ok[:,ii].T
     numer=(w@(delta[:,ii]*ok[:,ii,None]).transpose(1,0,2).reshape(len(ii),-1)).reshape(draws,len(risk),3)
     draws_delta+=(numer/np.maximum(den,1)[...,None]).mean(1)/len(ks)
    return dict(direct=pool(x).tolist(),risk_minus_direct=pool(delta).tolist(),paired95=np.quantile(draws_delta,[.025,.975],axis=0).T.tolist())
   match=None
   for i in range(20):
    l,h=grid[i:i+2,2]
    if min(l,h)-1e-10<=target[2]<=max(l,h)+1e-10:
     t=float(np.clip((target[2]-l)/(h-l),0,1)) if h!=l else 0.
     match=dict(interval=alpha[i:i+2].tolist(),upper_probability=t,**compare((1-t)*curves[:,:,i]+t*curves[:,:,i+1]))
     assert abs(match['risk_minus_direct'][2])<1e-7
     break
   for u,(acc,fix,damage) in zip(alpha,grid):table.append([mode,panel,u,acc,fix,damage])
   report[mode+'_'+panel]=dict(eligible=int(ok[:,which].sum()),risk=target.tolist(),fold_alpha=chosen,oof=compare(pred),matched_descriptive=match)
 with (out/'curve.csv').open('w') as f:
  w=csv.writer(f);w.writerow(['mode','panel','alpha','accuracy','repairs','damage']);w.writerows(table)
 (out/'direct_results.json').write_text(json.dumps(report,indent=2,allow_nan=False))
 lines=['# S89 · Direct vs RFR','Vectors are [accuracy, repairs, damage] per 100 items. Intervals paired by batch, conditional on realized decisions. Equal-damage mixtures are descriptive. No extrapolation.','']
 for k,v in report.items():
  lines.extend([k,'RFR '+str(v['risk']),'Direct out-of-fold '+str(v['oof']),'Matched '+str(v['matched_descriptive']),''])
 (out/'REPORT.md').write_text('\n'.join(lines))
 return report
