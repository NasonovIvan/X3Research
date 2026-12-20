"""Private scoring. Output is numeric only, no answer IDs, logits, keys or prompts."""
from pathlib import Path
import numpy as np,json,hashlib,gzip,zipfile,sys,csv,io
def read(p):return json.loads(p.read_bytes())
def sha(b):return hashlib.sha256(b).hexdigest()
M=['risk','top1','margin','forecast','mix','gain_ridge']
F=['early','direct','full']
def ingest(d,mode="main",shift_id=None,reference_dir=None):
 a=d/'analysis'
 if shift_id is not None:a=a/str(shift_id)
 a.mkdir(exist_ok=True,parents=True)
 root=Path(__file__).resolve().parent
 keys=read((reference_dir or d)/'gold.json')
 manifest=read(root/('quartz.json' if mode=='quartz' else 'manifest.json'))
 models=sorted(read(root/'payload.json')['models'])
 tasks=sorted(keys)
 if mode=='depth':
    design=read(root/'depth.json')
    models=sorted(design['tags']);tasks=sorted(design['tasks'])
    assert len(models)==17 and len(tasks)==20 and shift_id in (-1,1)
 else:assert len(models)==22 and len(tasks)==(20 if mode=='quartz' else 100)
 family=[read(root/'heads.json')['family'][m] for m in models]
 ids={t:[r['id'] for r in manifest if r['batch']==t] for t in tasks}
 pos=np.array([[r['position_sensitive'] for r in manifest if r['batch']==t] for t in tasks])
 shape=(len(models),len(tasks))
 correct=np.empty((*shape,3,96),dtype='i1');outside=np.empty((*shape,96),bool)
 timings=np.empty((*shape,3,6,10));rank=np.empty((*shape,3,6,96),dtype='u1')
 single=np.empty((*shape,3,3));setup=np.empty((len(models),4))
 if mode=="repeat":
     import base64
     assert shape==(22,100)
     z0=np.full((*shape,96,4),-np.inf,dtype=np.float32)
     shift=np.zeros_like(z0)
     refpair=np.empty((*shape,96,2),dtype=np.int8)
     labels=np.empty((100,96),dtype=np.int8)
     hashed=np.array([[sha(('RFR89/'+u).encode()) for u in ids[t]] for t in tasks],dtype='S64')
     assert np.unique(hashed).size==9600
 err=[];mx=0;allrows=[]
 for i,t in enumerate(models):
    v=json.loads(gzip.decompress((d/(t+'_trajectory.json.gz')).read_bytes()))
    if mode=='depth':
        v=v['shifts'][str(shift_id)]
        assert v['depths'][0]==design['depths'][t]+shift_id
    assert v['tag']==t and sorted(v['tasks'])==tasks
    assert v['calibration_count']==sum(v['gain']['classes'])==1728
    setup[i]=[v['setup_ms'][n] for n in ('calibration_forward','setup','probe','gain')]
    for j,task in enumerate(tasks):
     b=v['tasks'][task];assert b['ids']==ids[task] and len(set(b['ids']))==96 and len(b['runs'])==3
     assert b['width']<=v['warm']['width']
     gold=np.array([keys[task][k]['gold'] for k in b['ids']])
     ref=np.array([b['runs'][1]['single'][m]['pred'] for m in F])
     assert ref.shape==(3,96)
     k={'social':3,'wino':2,'quartz':2}.get(task.rsplit('_',1)[0],4)
     assert ref.min()>=0 and ref.max()<k and gold.min()>=0 and gold.max()<k
     if mode=="repeat":
         raw_pair=base64.b64decode(b['zv'],validate=True)
         assert sha(raw_pair)==b['sha']
         zv=np.frombuffer(raw_pair,dtype='<f4').reshape(2,96,k)
         assert np.isfinite(zv).all()
         z0[i,j,:,:k],shift[i,j,:,:k]=zv
         labels[j]=gold
         refpair[i,j]=ref[:2].T
         for name,pred,expected in [('alpha0',zv[0],ref[0]),('alpha1',zv[0]+zv[1],ref[1])]:
          bad=np.flatnonzero(pred.argmax(-1)!=expected)
          if bad.size:err.append([t,task,2,name,bad.tolist()])
     correct[i,j]=ref==gold
     outside[i,j]=(ref[1]!=ref[0])&(ref[1]!=ref[2])
     for r,u in enumerate(b['runs']):
      def check(name,p,q):
       bad=np.flatnonzero(np.asarray(p)!=q)
       if bad.size:err.append([t,task,r+1,name,bad.tolist()])
      mx=max(mx,u['cache_error'])
      for code,ii in u['errors'].items():err.append([t,task,r+1,'gpu_'+code,ii])
      assert sorted(u['sequence'])==sorted(M+F)
      for l,f in enumerate(F):
       check(f,u['single'][f]['pred'],ref[l])
       check('ref_'+f,u[['early','combined','cached'][l]],ref[l])
       single[i,j,r,l]=u['single'][f]['ms']
      for l,m in enumerate(M):
       y=u['runs'][m];o=np.asarray(y['order']);s=np.asarray(y['score'])
       assert np.isfinite(s).all() and sorted(o)==list(range(96)) and len(y['late'])==64
       check('rank_'+m,o,np.argsort(-s,kind='stable'))
       check('repeat_'+m,o,b['runs'][1]['runs'][m]['order'])
       check('early_'+m,y['early'],ref[0]);check('late_'+m,y['late'],ref[2,o[:64]])
       rank[i,j,r,l]=o.argsort()
       timings[i,j,r,l]=[y['early_ms']-y['rank_ms'],y['rank_ms'],*y['chunk_ms']]
 assert all(np.isfinite(v).all() and v.min()>0 for v in (timings,single,setup))
 if err:raise ValueError(err[:3])
 if mode=='repeat':
  np.savez_compressed(a/'direct.npz',z=z0,v=shift,y=labels,id_hash=hashed,reference=refpair,models=models,family=family,tasks=tasks,correct=correct,timings=timings,ranks=rank,single=single)
 np.savez_compressed(a/'observations.npz',models=models,family=family,tasks=tasks,position=pos,correct=correct,outside=outside,timings=timings,ranks=rank,single=single,setup=setup)
if __name__=='__main__':ingest(Path(sys.argv[1]).resolve())
