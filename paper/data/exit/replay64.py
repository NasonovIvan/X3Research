"""Recompute the exit-rule comparisons on CPU, from anonymized observations."""
from pathlib import Path
import numpy as np

METHODS = ['risk','forecast','margin','entropy','top1','logit_gap','kl','logit_l2',
           'hidden_l2','cosine','pabee','consistency']


def simulate(data, rep=1, quota=32, fixed=False):
    times = data['times'][rep]
    order = data['order'][rep]
    early, change = data['early'], data['change']
    assert np.all(np.diff(times, axis=-1)>0)
    lo, hi = times[...,0].max(2), times[...,-1].min(2)
    valid = np.ones_like(lo,dtype=bool) if fixed else lo<=hi
    ref = times[:,:,METHODS.index('margin'),quota//8]
    cap = np.clip(ref,lo,hi)
    count = valid.reshape(22,4,20).sum(2).repeat(20,1)
    assert count.min()>0
    weight = (20*valid/count)[...,None]
    n = np.arange(64)//8
    results, outcomes = {}, []
    for m,key in enumerate(METHODS):
        t = times[:,:,m]
        if fixed:
            frac = np.broadcast_to(np.arange(64)<quota,order[:,:,m].shape)
        else:
            frac = np.clip((cap[...,None]-t[...,:-1])/np.diff(t,axis=2),0,1)[...,n]
        selected = np.zeros_like(early,dtype=float)
        np.put_along_axis(selected,order[:,:,m],frac,axis=-1)
        delta = change*selected
        acc = (early+delta)*weight*100
        outcomes.append(acc)
        results[key] = [acc.mean(), selected.sum(2)[valid].mean(),
                        (np.maximum(delta,0)*weight).mean()*100,
                        (np.maximum(-delta,0)*weight).mean()*100]
    return np.array(outcomes), results, (valid.sum(), (valid&(cap!=ref)).sum(), cap[valid].mean())


def main(data):
    assert data['methods'].tolist()==METHODS
    assert data['order'].shape==(3,22,80,12,64)
    assert np.all(np.diff(np.sort(data['order'],axis=-1).astype(int),axis=-1)>0)
    a,table,support = simulate(data)
    assert support[:2]==(1757,346)
    print('Primary support / shifted / time (ms):',*support)
    print('Policy, accuracy (%), steps, repairs, damage, gain (pp), CI, wins/losses/ties')
    diffs = (a[0]-a[1:]).mean(axis=1).reshape(11,-1).T
    rng = np.random.default_rng(5709)
    samples = np.vstack([rng.multinomial(96,np.ones(96)/96,size=(100,80)).reshape(100,-1)@diffs
                         for _ in range(100)])/7680
    tests = {}
    groups = data['families']
    print('RFR', *[round(float(x),6) for x in table['risk']])
    for i,m in enumerate(METHODS[1:]):
        tail = .025 if m=='forecast' else .0025
        ci = np.quantile(samples[:,i],[tail,1-tail])
        x = (a[0]-a[i+1]).mean((1,2))
        nt = [int((x>1e-9).sum()),int((x< -1e-9).sum()),int((abs(x)<=1e-9).sum())]
        print(m,*(f'{v:.6f}' for v in table[m]+[x.mean(),*ci]),nt)
        tests[m] = dict(mean=x.mean(),ci=ci,counts=nt,median=np.median(x),
                        other17=x[~np.isin(groups,['ink','ouro'])].mean())
    print('Table 15: group and gains vs. Top-1 / Forecast')
    for g in sorted(set(groups)):
        print(g, *[round(float((a[0]-a[j])[groups==g].mean()),6) for j in (4,1)])
    print('Medians',tests['top1']['median'],tests['forecast']['median'])
    print('Table 11: columns follow',METHODS[1:])
    for name,args in [('first',(0,)),('third',(2,)),('q16',(1,16)),('q48',(1,48)),('fixed',(1,32,True))]:
        _,tmp,_=simulate(data,*args)
        for m in tests:
            tests[m][name]=tmp['risk'][0]-tmp[m][0]
        print(name,*[round(float(t[name]),6) for t in tests.values()])
    print('Other 17',*[round(float(t['other17']),6) for t in tests.values()])
    return table,tests,support


if __name__=='__main__':
    with np.load(Path(__file__).with_name('observations64.npz'),allow_pickle=False) as d:
        main(dict(d))
