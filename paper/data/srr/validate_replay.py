"""Independent integer counts by sorted indices; no masking by rank threshold."""
from pathlib import Path
import numpy as np,json
def verify(d):
 x=np.load(d/'observations.npz');r=np.load(d/'frozen.npz')
 out=json.loads((d/'results.json').read_text())
 early=x['early'];late=x['late'];names=['RFR','SRR','Mix','DirectGain','Top-1','Early','Full']
 for j,seed in enumerate(r['seeds']):
  for key in ('A','B1'):
   subset=np.flatnonzero((x['task']=='cosmos')==(key=='B1'))
   for k in (range(0,65,8) if j==0 else [32]):
    ref={row['method']:row for row in out['quotas' if j==0 else 'seeds'] if row['k']==k and row['seed']==seed and row['panel']==key}
    for l,name in enumerate(names):
     pred=early[:,subset].copy()
     if name=='Full':pred=late[:,subset].copy()
     if l<5:
      order=np.argsort(-r['scores'][j][:,subset],kind='stable') if l==1 else np.argsort(x['ranks'][:,:,max(0,l-1)][:,subset])
      idx=order[:,:,:k]
      np.put_along_axis(pred,idx,np.take_along_axis(late[:,subset],idx,axis=-1),axis=-1)
     q=ref[name]
     assert int(pred.sum())==q['hits'] and int((pred&~early[:,subset]).sum())==q['n_repairs'] and int((~pred&early[:,subset]).sum())==q['n_harms']
     if k==32 and j==0:
      assert int(pred.sum())==out['slices'][key]['methods'][name]['hits']
      for i,m in enumerate(x['models']):assert int(pred[i].sum())==out['slices'][key+'/models/'+m]['methods'][name]['hits']
 return True
if __name__=='__main__':print('verified',verify(Path('.')))
