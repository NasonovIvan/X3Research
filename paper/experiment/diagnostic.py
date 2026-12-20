"""Small forward-only diagnostic. No outcome labels."""
from pathlib import Path
import json,sys,hashlib,subprocess,os,time,zipfile,base64,gzip,io
ROOT=Path(__file__).parent.resolve()
read=lambda p:json.loads(p.read_bytes())
def sha(b):return hashlib.sha256(b).hexdigest()

from launch import weight_paths

def one(i,wd,inputs,out):
 import torch
 from torch.nn import functional as F
 from torch.nn.attention import sdpa_kernel,SDPBackend
 from contextlib import nullcontext
 import additional
 torch.manual_seed(7121);torch.set_num_threads(6)
 assert torch.cuda.device_count()==1 and 'H100' in torch.cuda.get_device_name(0)
 assert str(torch.__version__)=='2.14.1+cu130' and torch.version.cuda=='13.0'
 payload=read(ROOT/'payload.json')
 t='m055';cfg=payload['models'][t];report={'files':{}}
 files=weight_paths(t,wd,payload)
 net,run,head=additional.network(t,cfg,files)
 h=cfg['tokenizer_hash']
 rows={k:b['tokens'][h] for k,b in read(inputs/'prompts.json').items()}
 data={k:dict(width=max(len(x[0]) for x in v),rows=v[:8]) for k,v in rows.items()}
 assert len(data)==100
 real=F.scaled_dot_product_attention
 observed=[]
 def trace(q,k,v,**kwargs):
  out=real(q,k,v,**kwargs)
  if not observed:observed.extend([q,k,v,out])
  return out
 F.scaled_dot_product_attention=trace
 def hash_tensor(x):
  return sha(x.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
 @torch.inference_mode()
 def forward(b):
  observed.clear()
  rows=b['rows'];w=b['width']
  ids=torch.tensor([p+[0]*(w-len(p)) for p,_,_ in rows],device='cuda')
  am=torch.tensor([x for _,x,_ in rows],device='cuda')
  pos=torch.tensor([len(p)-1 for p,_,_ in rows],device='cuda')
  ri=torch.arange(8,device='cuda')
  e=cfg['depths'][1]
  hs=run(ids,ri,pos,[e])[:,0]
  z=head(hs.float()).gather(1,am).float()
  q,k,v,o=observed
  assert torch.isfinite(z).all() and len(observed)==4
  top=z.softmax(1).topk(2).values
  return dict(z=z.tolist(),margin=(top[:,1]-top[:,0]).tolist(),qkv=[hash_tensor(t) for t in (q,k,v)],attention=hash_tensor(o),hidden=hash_tensor(hs))
 report.update(device=torch.cuda.get_device_name(0),sms=torch.cuda.get_device_properties(0).multi_processor_count,
               torch=str(torch.__version__),cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
               enabled_cudnn=torch.backends.cuda.cudnn_sdp_enabled(),benchmark=torch.backends.cudnn.benchmark)
 result={}
 for mode,backend in [('default',None),('repeat',None),('flash',SDPBackend.FLASH_ATTENTION),('cudnn',SDPBackend.CUDNN_ATTENTION)]:
  try:
   with (nullcontext() if backend is None else sdpa_kernel(backend)):
    result[mode]={k:forward(b) for k,b in sorted(data.items())}
  except (RuntimeError,NotImplementedError) as err:
   if backend is None:raise
   report[mode+'_error']=type(err).__name__
  print('diagnostic',i,mode,len(result.get(mode,{})),flush=True)
 (out/('probe'+str(i)+'.json')).write_text(json.dumps(dict(metadata=report,runs=result),allow_nan=False))


if __name__=="__main__":
 wd,inputs,out=map(Path,sys.argv[1:4])
 out.mkdir(parents=True,exist_ok=True)
 if len(sys.argv)==5:
    one(int(sys.argv[4]),wd,inputs,out)
 else:
    for i in range(4):
        subprocess.run([sys.executable,__file__,str(wd),str(inputs),str(out),str(i)],check=True)
    records=[read(out/f'probe{i}.json')['runs'] for i in range(4)]
    reference=records[0]['default']
    counts={}
    for i,rec in enumerate(records):
        for mode,run in rec.items():
            assert set(run)==set(reference)
            counts[f'{i}/{mode}']={k:sum(run[t][k]!=reference[t][k] for t in reference)
                                   for k in ['qkv','attention','hidden','z']}
    (out/'changes.json').write_text(json.dumps(counts,indent=2))
