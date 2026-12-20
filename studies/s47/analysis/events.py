"""Paired discrimination conditional on a correctness transition with fixed cell support."""
from report import load,base,macro,R
import json,numpy as np
from collections import defaultdict
def pairs(cell,kind):
    if kind=='direction':
        positive=cell['fix'];negative=cell['harm'];score=cell['net']
    else:
        positive=cell[kind];negative=~positive;score=cell['p'+kind]
    if not positive.any() or not negative.any():return
    def wins(s):
        delta=s[positive,None]-s[negative][None,:]
        return (delta>0)+.5*(delta==0)
    return positive,negative,wins(score),wins(cell['margin'])
def compare(cells,groups,kind):
    # Positive random weights avoid removing an entire rare class from a cell.
    # Common weights across all models and both questions in each graph world.
    rng=np.random.default_rng(4513);w={}
    for gid in sorted({i for g in groups.values() for i in g}):w[gid]=rng.exponential(size=3000)
    weights={k:np.stack([w[g] for g in v],1) for k,v in groups.items()}
    models=defaultdict(list);tasks=defaultdict(list);pool=defaultdict(lambda:defaultdict(list))
    for c in cells:
        r=pairs(c,kind)
        if r is None:continue
        pos,neg,new,old=r;d=new-old
        u=weights[c['task']][:,pos];v=weights[c['task']][:,neg]
        reps=((u@d)*v).sum(1)/(u.sum(1)*v.sum(1))
        value=np.r_[d.mean(),reps]
        pool[c['task']][c['family']].append(value)
        models[c['tag']].append(value)
        tasks[c['task']].append((c,float(d.mean())))
    def item(x):
        return dict(delta=x[0],interval=np.quantile(x[1:],[.025,.975]).tolist())
    by_task={t:np.mean([np.mean(v,0) for v in table.values()],0) for t,table in pool.items()}
    return dict(overall=item(np.mean(list(by_task.values()),0)),tasks={k:item(x) for k,x in by_task.items()},
                models={k:dict(**item(np.mean(v,0)),n=len(v)) for k,v in models.items()})
def main():
    cells,groups,_,_=load()
    result={k:compare(cells,groups,k) for k in ('fix','harm','direction')}
    (R/'events.json').write_text(json.dumps(result,indent=2))
    for k,v in result.items():
        print(k,v['overall'],'positive models',sum(q['delta']>0 for q in v['models'].values()),len(v['models']))
if __name__=='__main__':main()
if __name__=='__main__':
    from matched import main as matching
    matching()
