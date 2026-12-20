"""Frozen test S55. All accuracy differences in percentage points."""
from report import R,S,H,load,merge,np,json,METHODS,base
from events import compare
import math,importlib.util,csv
from collections import Counter
B=10000
PRIMARY=['content-margin','mix-margin','mix-content']
EXTRA=['content-'+x for x in ('entropy','forecast','instability','text_only','anchor')]+['mix-'+x for x in ('entropy','forecast','instability','text_only','anchor')]
def old_load():
    spec=importlib.util.spec_from_file_location('r54',H/'s54/analysis/report.py')
    old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    return old.load()
def sign(x):
    a,b=int(sum(x>1e-9)),int(sum(x< -1e-9));n=a+b
    return dict(counts=[a,b,len(x)-n],p=min(1.,2*sum(math.comb(n,i) for i in range(min(a,b)+1))/2**n))
def ci(x,tests=1):
    return np.quantile(x,[.025/tests,1-.025/tests]).tolist()
def timed(cells,rep=1,mode='common'):
    rows={};skipped=[];shifted=0
    for c in cells:
        curves=c['runs'][rep];v=curves['margin'].times[4]
        if mode=='pair':curves={m:curves[m] for m in ['margin','content']}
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
def run(cells,rep=1,mode='common',keys=PRIMARY,seed=5509,heavy=False):
    panels=sorted(set(x['task'] for x in cells));tasks=sorted(set(t[:-2] for t in panels))
    assert len(panels)==16 and len(tasks)==4
    rows,skipped,shifted=timed(cells,rep,mode)
    fam={x['tag']:x['family'] for x in cells}
    count=Counter((k,t[:-2]) for k,t in rows)
    tags=sorted(k for k in fam if all(count[k,t] for t in tasks))
    full=[i for i,k in enumerate(tags) if all((k,p) in rows for p in panels)]
    names=sorted({fam[k] for k in tags})
    family=np.array([[fam[k]==f for k in tags] for f in names],float)
    grp=family/family.sum(1,keepdims=True)
    mask=np.array([[4/count[k,p[:-2]] if (k,p) in rows else 0 for p in panels] for k in tags])
    def matrix(m):
        return np.array([[rows[k,p][1][m].answer if (k,p) in rows else np.zeros(96) for p in panels] for k in tags])*mask[:,:,None]
    methods=sorted({m for key in keys for m in key.split('-')})
    A={m:matrix(m)*100 for m in methods}
    rng=np.random.default_rng(seed)
    if heavy:
        W=rng.multinomial(96,np.ones(96)/96,size=(B,16)).reshape(B,-1)/1536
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
            tasks=dict(zip(tasks,d.reshape(len(x),4,-1).mean((0,2)))))
        if heavy:
            z=W@d.T;boot[key]=z
            vals.update(ci95=ci(z.mean(1)),ci3=ci(z.mean(1),3),group_ci95=ci((z@grp.T).mean(1)),joint95=ci((z*gw).sum(1)),
               noink95=ci(z[:,np.array(tags)!='ink'].mean(1)),per_ci={k:ci(z[:,i]) for i,k in enumerate(tags)},
               per_adjusted={k:ci(z[:,i],len(tags)) for i,k in enumerate(tags)})
            if key in PRIMARY:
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
                        breakdown[m][attr]=value*100/(len(tags)*16)
                vals['parts']=breakdown
        out['tests'][key]=vals
    return out,boot
def direction(cells,groups):
    merged,g=merge(cells,groups)
    result={}
    for kind in ('chance','margin','s47','probe'):
        sample=[]
        for c in merged:
            f=c['forecasts'];s=.5*(1+np.asarray(f['forecast'])/np.maximum(np.asarray(f['instability']),1e-10))
            ref=dict(chance=np.zeros_like(s),margin=c['margin'],s47=s,probe=f['probe'])[kind]
            sample.append(dict(c,margin=ref))
        z=compare(sample,g,'direction',.05/3)
        if kind=='chance':
            dense=[c for c in sample if min(sum(c['fix']),sum(c['harm']))>=5]
            z['dense']=compare(dense,g,'direction',.05/3)['overall']
            z['dense_n']=len(dense)
        z['counts']=sign(np.array([v['delta'] for v in z['models'].values()]))['counts']
        z['equal_model']=float(np.mean([v['delta'] for v in z['models'].values()]))
        result[kind]=z
    return result
def main():
    cells,g,models,meta=load()
    assert len(models)==22
    primary,b=run(cells,keys=PRIMARY+EXTRA,heavy=True)
    res=dict(primary=primary,models=models,device=meta['device'],n_boot=B,delta_units='percentage points',
        mismatches=sum(c['mismatch'] for c in cells),max_cache_error=max(c['cache_error'] for c in cells),
        fix=int(sum(c['fix'].sum() for c in cells)),harm=int(sum(c['harm'].sum() for c in cells)),direction=direction(cells,g))
    for label,rep,mode in [('first',0,'common'),('third',2,'common'),('quota',1,'fixed'),('pair',1,'pair')]:
        res[label]=run(cells,rep,mode,keys=PRIMARY[:1] if mode=='pair' else PRIMARY)[0]
    prev,gg,_,_=old_load()
    assert not {k for a in g.values() for k in a}&{k for a in gg.values() for k in a}
    key=PRIMARY[0]
    old,z=run(prev,keys=[key],seed=5409,heavy=True)
    res['previous']=old
    x=primary['tests'][key];y=old['tests'][key]
    both=sorted(set(x['tags'])&set(y['tags']))
    combined=(z[key][:,[sorted(y['tags']).index(k) for k in both]]+b[key][:,[sorted(x['tags']).index(k) for k in both]])/2
    res['pooled_exploratory']=dict(tags={k:(x['tags'][k]+y['tags'][k])/2 for k in both},
        repeat_positive=[k for k in both if min(x['tags'][k],y['tags'][k])>1e-9],
        mean=np.mean([(x['tags'][k]+y['tags'][k])/2 for k in both]),ci95=ci(combined.mean(1)),
        per_ci={k:ci(combined[:,i]) for i,k in enumerate(both)},per_adjusted={k:ci(combined[:,i],len(both)) for i,k in enumerate(both)})
    a=primary['tests'][PRIMARY[1]];d=primary['tests'][PRIMARY[2]]
    res['mix_success']=bool(a['ci3'][0]>0 and a['counts'][0]>x['counts'][0] and d['mean']>=0)
    (R/'results.json').write_text(json.dumps(res,indent=2,allow_nan=False))
    for k in PRIMARY:print(k,[(field,primary['tests'][k][field]) for field in ('mean','ci3','median','counts','joint95')])
    print('mix success',res['mix_success'],'S54',y['mean'],y['equal_group'])
if __name__=='__main__':main()
