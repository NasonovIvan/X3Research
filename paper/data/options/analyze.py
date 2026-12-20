"""Paired CPU scorer. Uses only verified observations from the new comparison."""
from pathlib import Path
import numpy as np
import csv, json, sys

METHODS = ['RFR', 'no_option', 'Margin']
STRONG = ['loopq','ink','ouro','ouro26','think','think26']
PANELS = {'A':['hellaswag','social','wino','mmlu'], 'B1':['cosmos']}

def csvout(path, rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def intervals(values):
    values=values[np.isfinite(values)]
    return dict(valid=len(values), ci95=np.percentile(values,[2.5,97.5]).tolist() if len(values) else None)

def routing(times,orders,fixed):
    t=times.cumsum(-1)
    lo=t[...,0].max(-1)
    hi=t[...,-1].min(-1)
    ref=t[:,:,2,4]
    target=np.clip(ref,lo,hi)
    ok=lo<=hi
    j=np.clip((t<=target[...,None,None]).sum(-1)-1,0,7)
    if fixed:
        ok[:]=True
        j.fill(4)
    low=np.take_along_axis(t,j[...,None],-1)[...,0]
    high=np.take_along_axis(t,j[...,None]+1,-1)[...,0]
    w=np.clip((target[...,None]-low)/(high-low),0,1)
    if fixed:w.fill(0)
    cost=low+w*(high-low)
    if not fixed:np.testing.assert_allclose(cost[ok],np.broadcast_to(target[...,None],cost.shape)[ok],rtol=0,atol=1e-8)
    within=(low<=target[...,None])*(1-w)+(high<=target[...,None])*w
    prob=np.clip((j+w)[...,None]-orders.argsort(-1)//8,0,1)
    np.testing.assert_allclose(prob.sum(-1),8*(j+w),atol=1e-10)
    return prob,ok,cost,within,lo,hi,ref,target

def bootstrap(diff,ok,T,groups,draws):
    rng=np.random.default_rng(5709)
    unique,idx=np.unique(groups,return_inverse=True)
    gd=np.random.default_rng(5710).multinomial(len(unique),np.ones(len(unique))/len(unique),size=draws)[:,idx]
    questions={};batches={}
    for task in sorted(set(T)):
        indices=np.flatnonzero(T==task)
        valid=ok[:,indices]
        buf=np.zeros((draws,len(groups)))
        for h in indices:
            counts=rng.multinomial(96,np.ones(96)/96,size=draws)
            buf+=(counts.astype(float) @ diff[:,h].T)*ok[:,h]
        questions[task]=buf/(96*np.maximum(1,valid.sum(1)))
        counts=rng.multinomial(len(indices),np.ones(len(indices))/len(indices),size=draws)
        den=counts @ valid.T
        batches[task]=(counts @ (diff[:,indices].mean(-1)*valid).T)/np.where(den>0,den,np.nan)
    def summarize(tasks,ix):
        q=np.mean([questions[t][:,ix] for t in tasks],axis=0)
        b=np.mean([batches[t][:,ix] for t in tasks],axis=0)
        mult=gd[:,ix]
        den=mult.sum(1)
        joint=(mult*q).sum(1)/np.where(den>0,den,np.nan)
        return dict(questions=intervals(q.mean(1)),batches=intervals(b.mean(1)),groups_questions=intervals(joint))
    return summarize

def analyze(directory,draws=10000):
    integrity=json.loads((directory/'integrity.json').read_text())
    assert integrity['within_run']
    with np.load(directory/'observations.npz',allow_pickle=False) as z:
        models,groups,batches=z['models'],z['groups'],z['tasks']
        a,b=z['correct'].astype(float).transpose(2,0,1,3)
        times,orders,setup=z['times'],z['orders'],z['setup']
    T=np.array([t.rsplit('_',1)[0] for t in batches])
    assert len(set(models))==22 and len(set(groups))==7 and a.shape==(22,100,96)
    assert np.array_equal(np.unique(T,return_counts=True)[1],np.full(5,20))
    assert set(T)==set(sum(PANELS.values(),[])) and times.shape==(22,100,3,3,9)
    assert np.isfinite(times).all() and times.min()>0 and np.all(np.sort(orders,-1)==np.arange(96))
    strong=np.isin(models,STRONG)
    keep={'all':np.ones(22,bool),'strong6':strong,'other16':~strong,'without_ink_ouro':~np.isin(groups,['ink','ouro'])}
    assert [int(i.sum()) for i in keep.values()]==[22,6,16,17]
    tables={'models':[],'tasks':[],'support':[]}
    result=dict(integrity=integrity,draws=draws,seeds=[5709,5710],primary='k32/A/all',repeat=2)
    for mode,rep in [('k32',1),('time',1),('time_rep1',0),('time_rep3',2)]:
        fixed=mode=='k32'
        prob,ok,cost,within,lo,hi,ref,target=routing(times[:,:,rep],orders,fixed)
        move=prob*(b-a)[:,:,None,:]
        stats=dict(accuracy=100*(a[:,:,None,:]+move).mean(-1),repairs=100*np.maximum(move,0).mean(-1),
                   damage=100*np.maximum(-move,0).mean(-1),net=100*move.mean(-1),quota=prob.sum(-1),ms=cost)
        np.testing.assert_allclose(stats['net'],stats['repairs']-stats['damage'],atol=1e-10)
        if not fixed:stats['within']=within
        diff=100*(move[:,:,0]-move[:,:,1])
        changed=np.abs(prob[:,:,0]-prob[:,:,1]).sum(-1)
        positions=(orders[:,:,0]!=orders[:,:,1]).sum(-1)
        boot=bootstrap(diff,ok,T,groups,draws) if rep==1 else None
        for i,m in enumerate(models):
            for j,t in enumerate(batches):
                reason='fixed' if fixed else 'empty' if not ok[i,j] else 'up' if lo[i,j]>ref[i,j] else 'down' if hi[i,j]<ref[i,j] else 'none'
                tables['support'].append(dict(mode=mode,model=m,batch=t,low=lo[i,j],high=hi[i,j],reference=ref[i,j],
                    target=target[i,j] if not fixed and ok[i,j] else '',shift=reason))
        def summarize(tasks,mask):
            valid=mask[:,None]&np.isin(T,tasks)&ok
            active=mask.copy()
            weight=np.zeros(ok.shape)
            for task in tasks:
                sub=valid&(T==task)
                count=sub.sum(1)
                active&=count>0
                weight+=sub/np.maximum(count,1)[:,None]/len(tasks)
            info=dict(models=int(active.sum()),total=int(mask.sum()*np.isin(T,tasks).sum()),supported=int(valid.sum()),
                      shifted=int(((ref!=target)&valid).sum()) if not fixed else None,missing=models[mask&~active].tolist())
            if not active.any():return info
            weight[~active]=0
            np.testing.assert_allclose(weight.sum(-1),active.astype(float))
            average=lambda val:float((weight*val).sum()/active.sum())
            info['methods']={m:{k:average(v[:,:,l]) for k,v in stats.items()} for l,m in enumerate(METHODS)}
            x=(weight*diff.mean(-1)).sum(1)[active]
            info.update(pp=float(x.mean()),wins=int((x>1e-10).sum()),ties=int((abs(x)<=1e-10).sum()),losses=int((x< -1e-10).sum()),
                        rank_positions=average(positions),different_decisions=average(changed))
            if boot:info.update(boot(tasks,active))
            return info
        def tabulate(table,name,info):
            for m in METHODS:
                row=dict(mode=mode,name=name,method=m,supported=info['supported'],total=info['total'],models=info['models'])
                for k in ['accuracy','repairs','damage','net','quota','ms','within']:
                    row[k]=info.get('methods',{}).get(m,{}).get(k)
                for k in ['pp','wins','ties','losses','rank_positions','different_decisions']:
                    row[k]=info.get(k)
                row['paired_ci95']=info.get('questions',{}).get('ci95')
                tables[table].append(row)
        result[mode]={}
        for panel,tasks in PANELS.items():
            result[mode][panel]={k:summarize(tasks,mask) for k,mask in keep.items()}
            if rep==1:
                for i,m in enumerate(models):tabulate('models',panel+'/'+m,summarize(tasks,np.arange(22)==i))
                for task in tasks:tabulate('tasks',task,summarize([task],keep['all']))
    primary=result['k32']['A']['all']
    assert primary['supported']==primary['total']==1760 and result['k32']['B1']['all']['supported']==440
    result['positive_lower_bound']=bool(primary['questions']['ci95'][0]>0)
    for name,rows in tables.items():csvout(directory/(name+'.csv'),rows)
    csvout(directory/'setup.csv',[dict(model=m,RFR_ms=x[0],no_option_ms=x[1]) for m,x in zip(models,setup)])
    (directory/'summary.json').write_text(json.dumps(result,allow_nan=False,indent=2))
    return result

if __name__=='__main__':analyze(Path(sys.argv[1]))
