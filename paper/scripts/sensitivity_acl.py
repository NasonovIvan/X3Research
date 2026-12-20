"""Appendix H.2, CPU audit and table generation. Use a copy of the numerical supplement."""
import numpy as np
from pathlib import Path
import csv
root=Path(__file__).resolve().parents[1]
def write(name,rows):
    (root/'tables'/(name+'.tex')).write_text('\n'.join(rows+[r'\bottomrule'])+'\n')
def panels(d):
    tasks=np.array([i.split('_')[0] for i in d['tasks']])
    for name,b in [('Four tasks',False),('Cosmos QA',True)]:
        yield name,tasks,(tasks=='cosmos')==b
def turnover():
    d=np.load(root/'data/fresh/observations.npz',allow_pickle=False)
    early,_,late=d['correct'].astype(float).transpose(2,0,1,3)
    rfr,mix=[d['ranks'][:,:,1,i]<32 for i in [0,4]]
    assert (rfr.sum(-1)==32).all() and (mix.sum(-1)==32).all()
    rows=[]
    for name,_,sel in panels(d):
        slots=(rfr & ~mix)[:,sel].sum(-1).mean()
        a,b,c,e=[100*(s*v)[:,sel].mean() for v in (late>early,late<early) for s in (mix,rfr)]
        damage=[(s*(late<early))[:,sel].sum((1,2)) for s in (mix,rfr)]
        print(name,'lower / higher / equal damage',*[int(v.sum()) for v in (damage[0]>damage[1],damage[0]<damage[1],damage[0]==damage[1])])
        rows.append(('%s & %.2f & %.3f & %.3f & %.3f & %.3f & $%+.3f$'%(name,slots,a,b,c,e,b-e-a+c))+r'\\')
    write('turnover',rows)
def match(z):
    x,y=z[...,2:23],z[...,23:44]
    target=z[...,1,None]
    valid=(x[...,:-1]<=target)&(target<=x[...,1:])&(np.diff(x,axis=-1)>0)
    if not valid.any(-1).all():raise ValueError('No common damage range')
    i=valid.argmax(-1)
    take=lambda a,k:np.take_along_axis(a,k[...,None],axis=-1)[...,0]
    w=(z[...,1]-take(x,i))/(take(x,i+1)-take(x,i))
    return z[...,0]-take(y,i)-w*(take(y,i+1)-take(y,i)),i,w
def composition():
    d=np.load(root/'data/joint/repeat/observations.npz',allow_pickle=False)
    early,_,late=d['correct'].astype(float).transpose(2,0,1,3)
    times=d['timings'][:,:,1].cumsum(-1)[...,1:]
    lo,hi=times[...,0].max(-1),times[...,-1].min(-1)
    ok=lo<=hi
    B=np.clip(times[:,:,2,4],lo,hi)
    blocks=np.array([[np.interp(b,t,np.arange(9)) for b,t in zip(bb,tt)] for bb,tt in zip(B,times[:,:,0])])
    q=np.clip(blocks[...,None]-d['ranks'][:,:,1,0]//8,0,1)
    rfr=early+q*(late-early)
    g=np.load(root/'data/joint/repeat/grid.npz',allow_pickle=False)['correct'].astype(float)
    obs=100*np.concatenate([rfr.mean(-1,keepdims=True),np.maximum(early-rfr,0).mean(-1,keepdims=True),
             np.maximum(early[:,:,None]-g,0).mean(-1),g.mean(-1)],axis=-1)
    rows=[]
    for name,tasks,subset in panels(d):
        rng=np.random.default_rng(2160)
        levels=sorted(set(tasks[subset]))
        assert ok[:,subset].sum()==(1758 if len(levels)==4 else 440)
        groups=[('None',[]),('Inkling and Ouro',['ink','ouro']),('Inkling',['ink'])]
        results=[]
        for label,excluded in groups:
            models=np.where(~np.isin(d['family'],excluded))[0]
            z=np.zeros((10001,44))
            individual=np.zeros((len(models),44))
            for t in levels:
                use=tasks==t
                n=use.sum()
                draws=np.vstack([np.ones(n),rng.multinomial(n,np.full(n,1/n),size=10000)])
                for j,m in enumerate(models):
                    W=draws*ok[m,use]
                    assert W.sum(1).min()>0
                    avg=(W@obs[m,use])/W.sum(1,keepdims=True)
                    z+=avg/(len(models)*len(levels))
                    individual[j]+=avg[0]/len(levels)
            diff,i,w=match(z)
            left,right=np.quantile(diff[1:],[.025,.975])
            if not excluded:
                gap=individual[:,0]-((1-w[0])*individual[:,23+i[0]]+w[0]*individual[:,24+i[0]])
                print(name,'median and signs',np.median(gap),sum(gap>1e-8),sum(gap< -1e-8),sum(abs(gap)<=1e-8))
            results.append(('%s & %d & $%+.3f$ & $[%+.3f,%+.3f]$ & %s'%(name if not excluded else '',len(models),diff[0],left,right,label))+r'\\')
        if rows:rows.append(r'\midrule')
        rows.extend([results[0],results[2],results[1]])
    write('composition',rows)
def hours():
    totals={}
    with (root/'data/run_durations.csv').open() as f:
        for x in csv.DictReader(f):
            totals.setdefault(x['evaluation'],[]).append(float(x['seconds']))
    row=['GPU hours']
    for k in ('components','exit','main','adjacent','repeat','quartz'):
        assert len(totals[k])==(16 if k=='adjacent' else 22)
        row.append(f'{sum(totals[k])/3600:.2f}')
    write('hours',[' & '.join(row)+r'\\'])
if __name__=='__main__':
    turnover()
    composition()
    hours()
