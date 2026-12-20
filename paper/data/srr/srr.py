"""SRR (adapted). The scorer reads only calibration data and derived early features."""
from pathlib import Path
import numpy as np,torch,json,hashlib,time,random,platform,sys
from torch import nn
from torch.nn import functional as F
SEEDS=(42,17,73,101,2026)
EPOCHS=(10,25,50,100)
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def features(z,length,task):
 assert z.dtype==torch.float32 and len(z)==len(length)==len(task)
 w=z.isfinite().sum(1)
 assert torch.equal(z.isfinite(),torch.arange(z.size(1))[None,:]<w[:,None]) and w.min()>=2 and w.max()<=5
 a=torch.empty((len(z),6))
 for m in w.unique().tolist():
  ids=w==m
  logp=z[ids,:m].log_softmax(-1);p=logp.exp()
  top=p.topk(2).values
  a[ids]=torch.stack([top[:,0],top[:,0]-top[:,1],-(p*logp).sum(1),length[ids].float(),p.std(1,correction=0),logp.std(1,correction=0)],1)
 cat=torch.cat([F.one_hot(z.argmax(1),5),F.one_hot(task+1,7)[:,1:]],1).float()
 assert a.isfinite().all() and cat.size(1)==11
 return a,cat
def standard(x,y):
 avg=x[0].mean(0);sd=x[0].std(0,correction=0)
 def apply(t):
  return torch.cat([torch.where(sd>0,(t[0]-avg)/sd.clamp_min(1e-30),0.),t[1]],1)
 return apply(x),apply(y)
def fit(x,t,v,epochs,seed):
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 gen=torch.Generator().manual_seed(seed)
 x,v=standard(x,v)
 target=torch.stack([t==1,t==-1],1).float()
 n=len(x);pos=target.sum(0);active=(pos>0)&(pos<n)
 const=(pos+.5)/(n+1)
 heads=nn.ModuleList(nn.Sequential(nn.Linear(17,32),nn.ReLU(),nn.Linear(32,1)) for _ in range(2))
 opt=torch.optim.AdamW(heads.parameters(),lr=.001,weight_decay=.01)
 positive=(n-pos)/pos.clamp_min(1.)
 scores={};ph=hashlib.sha256()
 def logits(batch):return torch.cat([head(batch) for head in heads],1)
 for ep in range(1,max(epochs)+1):
  order=torch.randperm(n,generator=gen);ph.update(order.numpy().astype('<i4').tobytes())
  if active.any():
   for ix in order.split(64):
    opt.zero_grad(set_to_none=True)
    loss=F.binary_cross_entropy_with_logits(logits(x[ix]),target[ix],pos_weight=positive,reduction='none').mean(0)
    loss[active].sum().backward();opt.step()
  if ep in epochs:
   with torch.no_grad():
    s=torch.where(active,logits(v).sigmoid(),const)
    assert s.isfinite().all()
    scores[ep]=(s[:,0]-s[:,1]).reshape(-1,96).numpy()
 return scores,dict(n=n,pos=pos.tolist(),constant=(~active).tolist(),permutations=ph.hexdigest())
def rank(x):return np.argsort(np.argsort(-x,axis=-1,kind='stable'),axis=-1).astype('u1')
def train(root):
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
 start=time.monotonic()
 c=np.load(root/'calibration.npz');test=np.load(root/'test_inputs.npz')
 assert set(c.files)=={'numeric','category','target'} and set(test.files)=={'numeric','category'}
 t=torch.from_numpy(c['target'])
 assert t.shape==(22,1728) and set(t.unique().tolist())<={-1,0,1}
 for data,n in [(c,1728),(test,9600)]:
  assert data['numeric'].shape==(22,n,6) and data['category'].shape==(22,n,11)
 def row(data,i):return [torch.from_numpy(data[key][i]) for key in ('numeric','category')]
 raw=np.empty((5,22,100,96),'f4')
 info=[]
 for i in range(22):
  train=row(c,i)
  val=row(test,i)
  assert val[1][:,5:].count_nonzero()==0
  cv=[];fits=[];pan=torch.arange(1728)//576
  for fold in range(3):
   u=pan!=fold
   preds,h=fit([x[u] for x in train],t[i,u],[x[~u] for x in train],EPOCHS,42)
   cv.append([int(t[i,~u].numpy().reshape(6,96)[rank(preds[e])<32].sum()) for e in EPOCHS]);fits.append(h)
  epoch=EPOCHS[np.argmax(np.sum(cv,axis=0))]
  for j,seed in enumerate(SEEDS):
   preds,h=fit(train,t[i],val,[epoch],seed);raw[j,i]=preds[epoch];fits.append(h)
  info.append(dict(epoch=epoch,fold_net_counts=cv,fits=fits))
  print('scored',i+1,epoch,round(time.monotonic()-start,1),flush=True)
 ranks=rank(raw)
 assert np.all(np.sort(ranks,-1)==np.arange(96)) and np.all((ranks<32).sum(-1)==32)
 np.savez_compressed(root/'frozen.npz',ranks=ranks,scores=raw,seeds=SEEDS)
 report=dict(inputs={p:sha(root/p) for p in ['test_inputs.npz','calibration.npz']},sha256=sha(root/'frozen.npz'),epochs=EPOCHS,seeds=SEEDS,models=info,torch=str(torch.__version__),numpy=np.__version__,python=platform.python_version(),cpu=platform.machine(),seconds=time.monotonic()-start)
 (root/'frozen.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':train(Path(sys.argv[1] if len(sys.argv)>1 else '.'))
