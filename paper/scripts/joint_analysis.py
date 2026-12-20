"""Reproduce the readout comparison, figure, and separate QuaRTz table using NumPy."""
import csv, json, itertools, runpy
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
portable=here.name=='scripts'
root=here.parent if portable else here
data=root/'data/joint' if portable else root/'joint_data'
rep=data/'repeat'
qua=data/'quartz'
z=dict(np.load(rep/'observations.npz'))
grid=np.load(rep/'grid.npz')['correct']
assert np.array_equal(grid[:,:,[0,20]],z['correct'][:,:,:2])
task=np.array([t.split('_')[0] for t in z['tasks']])
fold=np.array([int(t.split('_')[-1])%5 for t in z['tasks']])
a,c,b=z['correct'].astype(float).transpose(2,0,1,3)
s=z['timings'][:,:,1].cumsum(-1)[...,1:]
lo=s[...,0].max(-1);hi=s[...,-1].min(-1)
B=np.clip(s[:,:,2,4],lo,hi)
parts=np.clip((B[...,None,None]-s[...,:-1])/np.diff(s,axis=-1),0,1)
rank=z['ranks'][:,:,1]
p=np.clip(parts.sum(-1)[...,None]-rank//8,0,1)
names=['risk','top1','margin','forecast','mix','gain_ridge','early','direct','full']
labels=['RFR','Top-1','Margin','Forecast','Mix','DirectGain','Early','Direct','Full']
def events(pred):
    d=pred-a[:,:,None]
    return np.stack([pred.mean(-1),d.clip(min=0).mean(-1),-d.clip(max=0).mean(-1)],-1)*100
scaled=events(grid)
report=json.loads((rep/'results.json').read_text())
rng=np.random.default_rng(861218)
panels={'A':'Four tasks','B1':'Cosmos QA'}
summary={}; curves=[]; pooled={}
for mode,select,ok in [('time',p,lo<=hi),('k32',rank<32,np.ones_like(lo,bool))]:
    pred=np.concatenate([a[:,:,None]+select*(b-a)[:,:,None],np.stack([a,c,b],2)],2)
    scores=events(pred)
    risk=scores[:,:,0]
    for key in panels:
        cond=mode+'_'+key
        keep=(task=='cosmos') if key=='B1' else (task!='cosmos')
        tasks=sorted(set(task[keep]))
        def pool(x,mask=keep):
            # First average valid batches per checkpoint and task.
            vals=[]
            for t in tasks:
                ix=mask&(task==t)
                v=ok[:,ix]
                assert v.any(1).all()
                vals.append(np.einsum('ij,ij...->i...',v/v.sum(1,keepdims=True),x[:,ix]))
            return np.mean(vals,axis=(0,1))
        obs=pool(scores)
        base=report['main' if mode=='time' else mode]['panels'][key]
        assert ok[:,keep].sum()==base['supported']
        np.testing.assert_allclose(obs,[[base['methods'][m][k] for k in ('accuracy','repairs','harms')] for m in names],atol=1e-10,rtol=0)
        target=obs[0]
        g=pool(scaled)
        pooled[cond]=g
        curves.extend([[mode,key,i/20,*v] for i,v in enumerate(g)])
        held=np.zeros_like(risk)
        choices=[]
        for i in range(5):
            train=keep&(fold!=i)
            test=keep&(fold==i)
            train_grid=pool(scaled,train)
            choices.append(max((j for j,x in enumerate(train_grid) if x[2]<=pool(risk,train)[2]+1e-10),key=lambda j:(train_grid[j,0],-j)))
            held[:,test]=scaled[:,test,choices[-1]]
        def compare(q):
            # Paired batch bootstrap conditional on selected coefficients.
            out=np.zeros((10000,3))
            for t in tasks:
                mask=task==t
                count=mask.sum()
                w=rng.multinomial(count,[1/count]*count,size=len(out))
                valid=ok[:,mask]
                denom=w@valid.T
                assert denom.min()>0
                for j in range(3):
                    x=(risk[:,mask,j]-q[:,mask,j])*valid
                    out[:,j]+=((w@x.T)/denom).mean(1)/len(tasks)
            return dict(direct=pool(q).tolist(),risk_minus_direct=pool(risk-q).tolist(),paired95=np.percentile(out,[2.5,97.5],axis=0).T.tolist())
        def mix(i,j):
            w=(target[2]-g[i,2])/(g[j,2]-g[i,2])
            return (1-w)*g[i,0]+w*g[j,0],w,i,j
        assert np.all(np.diff(g[:,2])>0)
        j=np.searchsorted(g[:,2],target[2])
        assert 0<j<len(g)
        _,w,i,j=mix(j-1,j)
        q=(1-w)*scaled[:,:,i]+w*scaled[:,:,j]
        assert abs(pool(q)[2]-target[2])<1e-9
        best,u,l,h=max(mix(i0,j0) for i0,j0 in itertools.combinations(range(21),2) if g[i0,2]<=target[2]<=g[j0,2])
        desc=dict(interval=[i/20,j/20],upper_probability=w,**compare(q))
        summary[cond]=dict(eligible=int(ok[:,keep].sum()),risk=target.tolist(),fold_alpha=[i/20 for i in choices],oof=compare(held),matched_descriptive=desc,
                           any_pair=dict(alpha=[l/20,h/20],upper_probability=u,gap=target[0]-best))
        print(cond,choices,'adjacent vs best pair',target[0]-pool(q)[0],target[0]-best)
(rep/'direct_results.json').write_text(json.dumps(summary,indent=2))
with (rep/'curve.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['mode','panel','alpha','accuracy','repairs','damage']);w.writerows(curves)
runpy.run_path(str(qua/'clusters.py'))['run'](qua)

def signed(x):return f'{x:+.3f}'
def ci(v):return '$['+signed(v[0])+','+signed(v[1])+']$'
def row(*args):return ' & '.join(args)+r'\\'
def save(tab,lines):
    (root/'tables'/(tab+'.tex')).write_text('\n'.join(lines+[r'\bottomrule'])+'\n')
def fmt(vec):return [f'{v:.3f}' for v in vec]
lines=[];details=[]
for key,panel in panels.items():
    if lines:lines.append(r'\midrule')
    p0=report['main']['panels'][key]
    for i,m in enumerate(names[1:6],1):
        gap=p0['gaps'][m]
        lines.append(row(panel if i==1 else '', labels[i],'$'+signed(gap['pp'])+'$',ci(gap['ci']),ci(gap['batches']),ci(gap['joint']),'/'.join(str(gap[k]) for k in ('wins','losses','ties'))))
save('joint_routers',lines)
for k,cell in summary.items():
    mode,key=k.split('_')
    if details:details.append(r'\midrule')
    prefix=panels[key]+(' (time)' if mode=='time' else ' (32)')
    for name,val in [('RFR',cell['risk']),('Scaled',cell['oof']['direct']),('Matched',cell['matched_descriptive']['direct']),('Full probe',pooled[k][-1])]:
        if name=='Full probe' and mode=='k32':continue
        diff=cell['risk'][0]-val[0]
        interval=ci(cell['oof']['paired95'][0]) if name=='Scaled' else ''
        details.append(row(prefix if name=='RFR' else '',name,*fmt(val),'---' if name=='RFR' else '$'+signed(diff)+'$',interval))
save('joint_readout',details)
cluster=json.loads((qua/'clusters.json').read_text())
qreport=json.loads((qua/'results.json').read_text())['main']['panels']['external']
lines=[]
for i,m in enumerate(names):
    v=qreport['methods'][m]
    if i==6:lines.append(r'\midrule')
    fields=[f"{v['accuracy']:.3f}",f"{v['repairs']:.3f}",f"{v['harms']:.3f}",f"{v['ms']:.2f}"]
    if i==4:fields[0]=r'\textbf{'+fields[0]+'}'
    for sample in ['main_all','main_test_val']:
        info=cluster[sample]
        fields.append(('$'+signed(info['risk_minus'][i-1])+'$ '+ci(info['paired95'][i-1])) if i else '---')
    lines.append(row(labels[i],*fields))
save('joint_quartz',lines)

fig=[r'\begin{tikzpicture}[x=1pt,y=1pt,font=\plotfont,text=ink,inner sep=0pt]',r'\path[use as bounding box] (0,0) rectangle (466,166);']
def at(x,y):return f'({x:.3f},{y:.3f})'
def node(x,y,t,opt=''):fig.append(r'\node['+opt+'] at '+at(x,y)+' {'+t+'};')
node(5,93,'Accuracy gain over Early (pp)','rotate=90')
for offset,(key,panel) in enumerate(panels.items()):
    x0=38+offset*222
    def point(d,g):return x0+d*32,30+g*94
    for tick in range(5):
        x,y=point(0,tick*.3)
        fig.append(r'\draw[gridgrey,line width=.4pt] '+at(x,y)+'--'+at(x+192,y)+';')
        node(x-5,y,f'{tick*.3:.1f}','anchor=east')
    for tick in range(7):
        x,y=point(tick,0)
        node(x,y-9,str(tick))
    node(x0+96,6,'New errors per 100 questions')
    node(x0+1,158,r'\textbf{'+panel+'}','anchor=west')
    cell=summary['time_'+key];curve=pooled['time_'+key]
    zero=curve[0,0]
    def loc(v):return point(v[2],v[0]-zero)
    dots=[at(*loc(v)) for v in curve]
    fig.append(r'\draw[ochre,line width=1.35pt] '+'--'.join(dots)+';')
    for dot in dots:fig.append(r'\fill[ochre] '+dot+' circle (1.55pt);')
    x,y=loc(cell['risk']);u,h=loc(cell['matched_descriptive']['direct'])
    fig.append(r'\draw[ocean,dashed,line width=1pt] '+at(x,y)+'--'+at(u,h)+';')
    fig.append(r'\fill[ocean] '+at(x-3,y-3)+' rectangle '+at(x+3,y+3)+';')
    fig.append(r'\draw[draw=ochre,fill=white,line width=1pt] '+at(u,h)+' circle (2.5pt);')
    node(x-6,y+3,r'\textbf{RFR} (ours)','text=ocean,anchor=east,fill=white,inner sep=.5pt')
    node(x+4,(y+h)/2+4,'+'+f"{cell['matched_descriptive']['risk_minus_direct'][0]:.3f}",'text=ocean,anchor=west,fill=white,inner sep=1pt')
    x,y=loc(curve[-1]);node(x+2,y-14,r'$\alpha=1$','text=ochre')
    node(x0+190,158,r'\textbf{Direct} $\alpha=0,0.05,\ldots,1$','anchor=east,text=ochre')
(root/'figures/readout.tex').write_text('\n'.join(fig+[r'\end{tikzpicture}'])+'\n')
