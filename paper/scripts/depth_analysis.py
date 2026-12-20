"""Reproduce the depth sensitivity tables with paired batch bootstraps."""
from pathlib import Path
import numpy as np
import csv
here=Path(__file__).resolve().parent
portable=here.name=='scripts'
root=here.parent if portable else here
data=root/'data/depth' if portable else root/'depth_data'
fresh=root/'data/fresh' if portable else root/'data/fresh'
starts=['early','nominal','late']
methods=['risk','top1','margin','forecast','mix','gain_ridge','early','direct','full']
z=[np.load(data/(s+'.npz')) for s in starts]
audit=np.load(data/'audit.npz')
for f in z:
    for key in ['models','tasks','position','family']:
        assert np.array_equal(f[key],z[1][key])
with np.load(fresh/'observations.npz') as f:
    i=[f['models'].tolist().index(t) for t in z[1]['models']]
    j=[f['tasks'].tolist().index(t) for t in z[1]['tasks']]
    for key in z[1].files:
        x=f[key]
        sub=x[i] if key in ['models','family','setup'] else x[j] if key in ['tasks','position'] else x[i][:,j]
        assert np.array_equal(sub,z[1][key]),key
T=np.array([k.split('_')[0] for k in z[0]['tasks']])
panels={'Four tasks':T!='cosmos','Cosmos QA':T=='cosmos'}
keep=~audit['masks'].any(axis=1)
print('Different letters',audit['masks'].sum((0,2,3)),'different correctness',
      [(z[i]['correct'][:,:,2]!=z[i+1]['correct'][:,:,0]).sum().item() for i in [0,1]])
for panel,sel in panels.items():
    print(panel,'omitted',(~keep[:,sel]).sum(),'of',keep[:,sel].size,'partial exit',audit['partial'][sel].mean(0)[:2])

def weights(rng,sel,align=False):
    names=sorted(set(T[sel]))
    w=np.zeros((10000,len(T)))
    for task in names:
        ix=T==task
        assert ix.sum()==4
        if align:
            # Skip within-batch draws used for a separate item bootstrap.
            for _ in range(4): rng.multinomial(96,np.ones(96)/96,size=10000)
        w[:,ix]=rng.multinomial(4,[.25]*4,size=10000)/(4*len(names))
    return w

W=weights(np.random.default_rng(5709),np.ones(len(T),bool),True)
rows={}; fixed={}; changes={}
def gaps(batch,sel,w):
    g=batch[:,[0]]-batch
    return np.stack((g[sel].mean(0),*np.quantile(w@g,[.025,.975],axis=0)),1)
for start,f in zip(starts,z):
    a,c,b=f['correct'].astype(float).transpose(2,0,1,3)
    r=f['ranks'][:,:,1]
    t=f['timings'][:,:,1].cumsum(-1)[...,1:]
    lo=t[...,0].max(-1); hi=t[...,-1].min(-1)
    assert (lo<=hi).all() and (np.diff(t)>0).all()
    B=np.clip(t[:,:,2,4],lo,hi)
    print(start,'target shifted',np.sum(B!=t[:,:,2,4]))
    frac=np.clip((B[...,None,None]-t[...,:-1])/np.diff(t,axis=-1),0,1)
    assert np.allclose(t[...,0]+(frac*np.diff(t,axis=-1)).sum(-1),B[...,None])
    for mode,s in [('main',np.clip(frac.sum(-1)[...,None]-r//8,0,1)),('k32',r<32)]:
        delta=np.concatenate((s*(b-a)[:,:,None,:],np.stack([a-a,c-a,b-a],2)),2)
        acc=a[:,:,None,:]+delta
        batch=100*acc.mean((0,3))
        if mode=='k32':
            fixed[start,'original']=batch
            # Preserve the policy and equal checkpoint and batch weights.
            fixed[start,'concordant']=100*((acc*keep[:,:,None]).sum(-1)/keep.sum(-1)[:,:,None]).mean(0)
        for panel,sel in panels.items():
            w=W*sel
            w/=w.sum(1,keepdims=True)
            out=gaps(batch,sel,w)
            for i,m in enumerate(methods):
                v=delta[:,sel,i]
                rows[start,mode,panel,m]=[batch[sel,i].mean(),100*v.clip(min=0).mean(),
                                         -100*v.clip(max=0).mean(),*out[i]]
rng=np.random.default_rng(888701)
for start in ['early','late']:
    for panel,sel in panels.items():
        w=weights(rng,sel)
        for sample in ['original','concordant']:
            g=gaps(fixed[start,sample]-fixed['nominal',sample],sel,w)
            for m,row in zip(methods,g):
                changes[start,panel,sample,m]=row
            print(start,panel,sample,'Forecast contrast',g[3])
for file,head,vals in [
    ('policies','start,mode,panel,method,accuracy,repairs,damage,rfr_minus,lower,upper',rows),
    ('changes','start,panel,sample,method,gap_change_vs_nominal,lower,upper',changes)]:
    with (data/(file+'.csv')).open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(head.split(','))
        for key,v in vals.items(): writer.writerow([*key,*v])
def signed(x): return f'{x:+.3f}'
def ci(v):return '$'+signed(v[-3])+r'\;['+signed(v[-2])+', '+signed(v[-1])+']$'
for mode in ['main','k32']:
    lines=[]
    for panel in panels:
        if lines:lines.append(r'\midrule')
        for n,start in enumerate(starts):
            def row(m):return rows[start,mode,panel,m]
            cells=[panel if n==0 else '',[r'$d-1$',r'$d$',r'$d+1$'][n]]
            if mode=='main':
                cells.extend(f'{x:.3f}' for x in row('risk')[:3])
                cells.extend(ci(row(m)) for m in ['top1','forecast'])
            else:
                cells.extend('$'+signed(row(m)[3])+'$' for m in ['top1','mix','gain_ridge'])
                cells.extend([ci(row('forecast')),ci(changes[start,panel,'original','forecast']) if n!=1 else 'Reference'])
            lines.append(' & '.join(cells)+r'\\')
    lines.append(r'\bottomrule')
    (root/'tables'/('depth_'+mode+'.tex')).write_text('\n'.join(lines)+'\n')
