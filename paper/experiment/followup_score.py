"""Validate local trajectories before computing any comparisons."""
from score import ingest, read, sha, M as methods, F
from pathlib import Path
import numpy as np,json,gzip,sys
from direct import calc
ROOT=Path(__file__).resolve().parent
M=methods+F


def probe(D,P):
    out=D/'analysis'
    out.mkdir(exist_ok=True)
    with np.load(P/'analysis/observations.npz',allow_pickle=False) as t:
     models=t['models'].tolist();tasks=t['tasks'].tolist()
     fields={k:t[k] for k in ('timings','ranks','single','correct','family','models','tasks')}
    assert len(models)==22 and len(tasks)==100
    z=np.full((22,100,96,4),-np.inf,dtype=np.float32);v=np.zeros_like(z)
    y=np.empty((100,96),np.int8);ids=np.empty_like(y,dtype='S64');ref=np.empty((22,100,96,2),np.int8)
    keys=read(P/'gold.json')
    for i,tag in enumerate(models):
      old,new=[json.loads(gzip.decompress((d/(tag+'_trajectory.json.gz')).read_bytes())) for d in (P,D)]
      assert old['depths'][0]==new['depths'][0] and new['tag']==old['tag']==tag
      for j,name in enumerate(tasks):
       x=old['tasks'][name];q=new['tasks'][name]
       assert x['ids']==q['ids']
       y[j]=[keys[name][u]['gold'] for u in x['ids']]
       ids[j]=[sha(('RFR86/'+u).encode()) for u in q['ids']]
       za,va=[np.asarray(q[m],np.float32) for m in ['z','v']]
       assert sha(za.tobytes()+va.tobytes())==q['sha']
       z[i,j,:,:za.shape[1]]=za;v[i,j,:,:va.shape[1]]=va
       for r in x['runs']:
        assert r['early']==x['runs'][1]['early'] and r['combined']==x['runs'][1]['combined']
       ref[i,j]=np.array([x['runs'][1][m] for m in ('early','combined')]).T
    assert len(np.unique(ids))==9600
    mismatch=np.stack([z.argmax(-1),(z+v).argmax(-1)],-1)!=ref
    np.savez_compressed(out/'direct.npz',z=z,v=v,y=y,id_hash=ids,reference=ref,**fields)
    status=dict(pairs=int(ref.size//2),errors=mismatch.sum((0,1,2)).tolist(),by_model=dict(zip(models,mismatch.sum((1,2)).tolist())),sha256=sha((out/'direct.npz').read_bytes()),verified=not mismatch.any())
    (out/'integrity.json').write_text(json.dumps(status,indent=2))
    if status['verified']:
        calc(out)
    else:
        raise ValueError("Endpoint disagreement. See integrity.json. Use the same-run repeat.")


def nominal(out,base):
 design=read(ROOT/'depth.json')
 with np.load(base/'analysis/observations.npz') as z:
  m=[z['models'].tolist().index(t) for t in sorted(design['tags'])]
  t=[z['tasks'].tolist().index(k) for k in sorted(design['tasks'])]
  data={k:(z[k][m] if k in ('models','family','setup') else z[k][t] if k in ('tasks','position') else z[k][m][:,t]) for k in z.files}
 (out/'0').mkdir(exist_ok=True)
 np.savez_compressed(out/'0/observations.npz',**data)
def paired(out):
 acc={};rng=np.random.default_rng(888701)
 for shift in [0,-1,1]:
  with np.load(out/str(shift)/'observations.npz') as d:
   if not shift:tags=d['models'];tasks=d['tasks']
   assert np.array_equal(d['models'],tags) and np.array_equal(d['tasks'],tasks)
   a,c,b=d['correct'].astype(float).transpose(2,0,1,3)
   r=d['ranks'][:,:,1]
   x=a[:,:,None,:]+(r<32)*(b-a)[:,:,None,:]
   acc[shift]=100*np.concatenate([x,np.stack([a,c,b],2)],2).mean((0,3))
 kinds=np.array([k.split('_')[0] for k in tasks])
 rows={}
 for shift in [-1,1]:
  diff=acc[shift]-acc[0]
  for panel,select in [('A',kinds!='cosmos'),('B1',kinds=='cosmos')]:
   draws=np.zeros((10000,len(M)))
   names=sorted(set(kinds[select]))
   for name in names:
    v=diff[kinds==name];assert len(v)==4
    draws+=rng.multinomial(4,[.25]*4,size=10000)@v/(4*len(names))
   z=diff[select].mean(0);g=draws[:,:1]-draws
   rows[panel+str(shift)]={k:dict(delta_accuracy=float(z[i]),delta_vs_RFR_gap=float(z[0]-z[i]),gap_change_95=np.quantile(g[:,i],[.025,.975]).tolist(),accuracy_change_95=np.quantile(draws[:,i],[.025,.975]).tolist()) for i,k in enumerate(M)}
 (out/'change_at_32.json').write_text(json.dumps(rows,allow_nan=False,indent=2))
def depth(D,base):
 from replay_depth import analyze
 out=D/'analysis'
 out.mkdir(exist_ok=True)
 nominal(out,base)
 for shift in [-1,1]:ingest(D,"depth",shift,base)
 paired(out)
 lines=['# S88 · Adjacent depth sensitivity','S82 nominal is an archived reference. Fixed 32 and matched expected time are separate.','shift | mode | panel | method | accuracy | repair | damage | ms | supported','---|---|---|---|---|---|---|---|---']
 for shift in (0,-1,1):
  result=analyze(out/str(shift)/'observations.npz')
  for key in ('main','k32'):
   for panel in ['A','B1']:
    v=result[key]['panels'][panel]
    for k,m in v.get('methods',{}).items():
     lines.append(f"{shift} | {key} | {panel} | {k} | "+' | '.join(f'{m[n]:.4f}' for n in ('accuracy','repairs','harms','ms'))+f" | {v['supported']}")
 (out/'REPORT.md').write_text('\n'.join(lines))

if __name__=="__main__":
    d=Path(sys.argv[1]).resolve()
    mode=(d/"protocol.txt").read_text().strip()
    if mode in ("probe","depth"):
        (probe if mode=="probe" else depth)(d,Path(sys.argv[2]).resolve())
    elif mode=="repeat":
        ingest(d,mode)
        calc(d/"analysis")
    elif mode=="quartz":
        from replay_quartz import analyze
        ingest(d,mode)
        analyze(d/"analysis/observations.npz")
    else:
        raise ValueError("Use build_srr.py for the calibration run")
