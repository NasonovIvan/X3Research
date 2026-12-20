"""Frozen test S56. All accuracy differences in percentage points."""
from report import R,S,H,load,merge,np,json,METHODS,base
from events import compare
import math,importlib.util,csv
from collections import Counter
B=10000
PRIMARY=['mix-forecast']
SECONDARY=['cross-forecast','cross-mix','mix-margin','cross-margin','content-forecast','mix-entropy','mix-instability','mix-content','mix-zero']
def sign(x):
    a,b=int(sum(x>1e-9)),int(sum(x< -1e-9));n=a+b
    return dict(counts=[a,b,len(x)-n],p=min(1.,2*sum(math.comb(n,i) for i in range(min(a,b)+1))/2**n))
def ci(x,tests=1):
    return np.quantile(x,[.025/tests,1-.025/tests]).tolist()
def timed(cells,rep=1,mode='common',quota=32):
    rows={};skipped=[];shifted=0
    for c in cells:
        curves=c['runs'][rep];v=curves['margin'].times[quota//8]
        if mode=='pair':v=curves['forecast'].times[4];curves={m:curves[m] for m in ['forecast','mix']}
        if mode=='common':
            left=max(x.times[0] for x in curves.values());right=min(x.times[-1] for x in curves.values())
            if left>right:
                skipped.append([c['tag'],c['task']]);continue
            u=np.clip(v,left,right);shifted+=int(u!=v);v=u
        opts={m:x.fixed() if mode=='fixed' else x.at(v) for m,x in curves.items()}
        if any(x.status!='supported' for x in opts.values()):
            skipped.append([c['tag'],c['task']]);continue
        rows[c['tag'],c['task']]=(c,opts,v)
    return rows,skipped,shifted
def run(cells,rep=1,mode='common',keys=PRIMARY,seed=5609,heavy=False,quota=32):
    panels=sorted(set(x['task'] for x in cells));tasks=sorted(set(t[:-2] for t in panels))
    J=len(panels)//len(tasks);assert len(panels)==len(tasks)*J
    rows,skipped,shifted=timed(cells,rep,mode,quota)
    fam={x['tag']:x['family'] for x in cells}
    count=Counter((k,t[:-2]) for k,t in rows)
    tags=sorted(k for k in fam if all(count[k,t] for t in tasks))
    full=[i for i,k in enumerate(tags) if all((k,p) in rows for p in panels)]
    names=sorted({fam[k] for k in tags})
    family=np.array([[fam[k]==f for k in tags] for f in names],float)
    grp=family/family.sum(1,keepdims=True)
    mask=np.array([[J/count[k,p[:-2]] if (k,p) in rows else 0 for p in panels] for k in tags])
    def matrix(m):
        return np.array([[rows[k,p][1][m].answer if (k,p) in rows else np.zeros(96) for p in panels] for k in tags])*mask[:,:,None]
    methods=sorted({m for key in keys for m in key.split('-')})
    A={m:matrix(m)*100 for m in methods}
    rng=np.random.default_rng(seed)
    if heavy:
        W=rng.multinomial(96,np.ones(96)/96,size=(B,len(panels))).reshape(B,-1)/(96*len(panels))
        gw=rng.multinomial(len(names),np.ones(len(names))/len(names),size=B)@family
        gw/=gw.sum(1,keepdims=True)
    out=dict(used=len(rows),skipped=skipped,shifted=shifted,full=[tags[i] for i in full],excluded=sorted(set(fam)-set(tags)),
        accuracy={m:float(v.mean()) for m,v in A.items()},mean_n={m:float(np.mean([o[m].n for c,o,v in rows.values()])) for m in methods},
        avg_cap_ms=None if mode=='fixed' else float(np.mean([v for c,o,v in rows.values()])),tests={})
    boot={}
    for key in keys:
        a,b=key.split('-')
        d=(A[a]-A[b]).reshape(len(tags),-1)
        x=d.mean(1);avg=x.mean();g=grp@x
        vals=dict(mean=avg,median=np.median(x),**sign(x),equal_group=g.mean(),
            groups=dict(zip(names,g)),leave_out={f:x[family[i]==0].mean() for i,f in enumerate(names)},
            complete=dict(mean=x[full].mean() if full else None,**sign(x[full])),tags=dict(zip(tags,x)),
            tasks=dict(zip(tasks,d.reshape(len(x),len(tasks),-1).mean((0,2)))))
        if heavy:
            z=W@d.T;boot[key]=z
            vals.update(ci95=ci(z.mean(1)),ci2=ci(z.mean(1),2),group_ci95=ci((z@grp.T).mean(1)),joint95=ci((z*gw).sum(1)),
               noink95=ci(z[:,np.array(tags)!='ink'].mean(1)),per_ci={k:ci(z[:,i]) for i,k in enumerate(tags)},
               per_adjusted={k:ci(z[:,i],len(tags)) for i,k in enumerate(tags)})
            if key in PRIMARY+SECONDARY:
                # Budget accounting and observed repairs/damage selected, per 100 questions.
                breakdown={}
                for m in (a,b):
                    breakdown[m]={}
                    for attr in ('fix','harm'):
                        value=0.
                        for i,k in enumerate(tags):
                            for j,p in enumerate(panels):
                                if (k,p) not in rows:continue
                                c,o,_=rows[k,p];value+=mask[i,j]*np.mean(o[m].chosen*c[attr])
                        breakdown[m][attr]=value*100/(len(tags)*len(panels))
                vals['parts']=breakdown
        out['tests'][key]=vals
    return out,boot
from collections import defaultdict
def intervals(tagseries,fams):
    tags=sorted(tagseries)
    x=np.stack([tagseries[k] for k in tags])
    y=x.mean(0)
    names=sorted({fams[t] for t in tags})
    family=np.array([[fams[k]==f for k in tags] for f in names],float)
    rng=np.random.default_rng(591);gw=rng.multinomial(len(names),np.ones(len(names))/len(names),size=len(y)-1)@family
    gw/=gw.sum(1,keepdims=True)
    noink=x[np.array(tags)!='ink'].mean(0)
    return dict(mean=y[0],ci2=ci(y[1:],2),ci95=ci(y[1:]),joint95=ci((x[:,1:].T*gw).sum(1)),
        noink=noink[0],noink95=ci(noink[1:]),**sign(x[:,0]),tags=dict(zip(tags,x[:,0])),
        leave_out={f:x[family[i]==0,0].mean() for i,f in enumerate(names)})
def direction(merged,g,mn=1,exclude=False):
    rng=np.random.default_rng(4513)
    weights={k:rng.exponential(size=(4000,len(ids))) for k,ids in sorted(g.items())}
    fam={c['tag']:c['family'] for c in merged}
    by=defaultdict(lambda:defaultdict(list));tasks=defaultdict(lambda:defaultdict(list))
    for c in merged:
        t=c['task'];tag=c['tag']
        if exclude and t=='wino':continue
        pos,neg=c['fix'],c['harm']
        if min(sum(pos),sum(neg))<mn:continue
        w=weights[t];u,v=w[:,pos],w[:,neg]
        f=c['forecasts'];s47=.5*(1+np.asarray(f['forecast'])/np.maximum(np.asarray(f['instability']),1e-10))
        scores={'forecast':s47.clip(0,1),'content':f['sign'],'cross':f['cross_sign'],'zero':f['zero_sign'],'margin':f['margin']}
        for method,s in scores.items():
            d=s[pos,None]-s[neg][None,:]
            wins=(d>0)+.5*(d==0)
            z=np.r_[wins.mean(),((u@wins)*v).sum(1)/(u.sum(1)*v.sum(1))]
            by[method][tag].append(z)
            tasks[t][method].append(z[0])
    items={m:{k:np.mean(v,0) for k,v in obj.items()} for m,obj in by.items()}
    for a,b in [('cross','content'),('cross','forecast'),('cross','margin'),('zero','margin'),('content','forecast')]:
        items[a+'-'+b]={k:v-items[b][k] for k,v in items[a].items()}
    d={m:intervals(v,fam) for m,v in items.items()}
    d['above_half']={m:sign(np.array(list(d[m]['tags'].values()))-.5)['counts'] for m in by}
    d['by_task']={k:{m:float(np.mean(z)) for m,z in v.items()} for k,v in tasks.items()}
    d['n_cells']=sum(map(len,by['cross'].values()))
    return d
def proper(cells):
    y=np.concatenate([c['fix'][c['changed']] for c in cells]).astype(float)
    arr={m:np.concatenate([np.asarray(c['forecasts'][m])[c['changed']] for c in cells]) for m in ['sign','zero_sign','cross_sign','forecast','instability']}
    arr['forecast']=.5*(1+arr['forecast']/np.maximum(arr.pop('instability'),1e-10))
    arr['chance']=np.full(len(y),.5)
    out={}
    for m,p in arr.items():
        p=p.clip(1e-7,1-1e-7)
        bins=np.floor(p*10).astype(int)
        out[m]=dict(brier=np.mean((y-p)**2),nll=-np.mean(y*np.log(p)+(1-y)*np.log(1-p)),ece=sum(abs(np.sum((p-y)[bins==i])) for i in range(10))/len(y),n=len(y),prevalence=y.mean())
    return out
def panel_boot(cells,keys):
    rows,_,_=timed(cells)
    tags=sorted(set(k for k,t in rows));tasks=sorted(set(t for k,t in rows))
    tags=[k for k in tags if all((k,t) in rows for t in tasks)]
    if not tags:return {}
    rng=np.random.default_rng(569)
    J=len(tasks)//4
    w=rng.multinomial(J,[1/J]*J,size=(B,4)).reshape(B,-1)/len(tasks)
    out={}
    for k in keys:
        a,b=k.split('-')
        arr=np.array([np.mean([100*(rows[tag,t][1][a].answer-rows[tag,t][1][b].answer).mean() for tag in tags]) for t in tasks])
        out[k]=dict(mean=arr.mean(),ci2=ci(w@arr,2),n=len(tags))
    return out
def main():
    c,g,models,meta=load()
    assert len(models)==22 and len(c)==528
    assert len({i for ids in g.values() for i in ids})==2304
    out=dict(device=meta['device'],models=models,mismatch=sum(x['mismatch'] for x in c),cache_error=max(x['cache_error'] for x in c),
        fix=int(sum(x['fix'].sum() for x in c)),harm=int(sum(x['harm'].sum() for x in c)),early=100*np.mean([x['correct'] for x in c]),n_boot=B)
    out['late']=out['early']+100*(out['fix']-out['harm'])/(len(c)*96)
    out['primary']=run(c,keys=PRIMARY+SECONDARY,heavy=True)[0]
    keys=PRIMARY+SECONDARY[:4]
    for name,r,mode,quota in [('first',0,'common',32),('third',2,'common',32),('fixed',1,'fixed',32),('pair',1,'pair',32),('q16',1,'common',16),('q48',1,'common',48)]:
        out[name]=run(c,r,mode,PRIMARY if mode=='pair' else keys,quota=quota)[0]
    out['panel']=panel_boot(c,keys)
    out['no_wino']=run([x for x in c if not x['task'].startswith('wino')],keys=keys,heavy=True)[0]
    merged,g=merge(c,g)
    out['proper']=proper(c)
    out['direction']=direction(merged,g)
    out['dense']=direction(merged,g,5)
    out['dir_no_wino']=direction(merged,g,exclude=True)
    out['primary_success']=[bool(v['ci2'][0]>0) for v in (out['primary']['tests']['mix-forecast'],out['direction']['cross-content'])]
    (R/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False))
    print('tests',out['primary_success'])
if __name__=='__main__':main()
