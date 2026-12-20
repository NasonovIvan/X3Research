"""Exploratory reproducibility of event direction, with task-specific support."""
from evaluate55 import *
def sample(n):
    if n==55:c,g,_,_=load();return merge(c,g)
    spec=importlib.util.spec_from_file_location('r'+str(n),H/f's{n}/analysis/report.py')
    old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    c,g,_,_=old.load();rows,ids=old.merge(c,g)
    if n==54:
        for x in rows:x['net']=x['forecasts']['sign']
    return rows,ids
def join(data):
    pool={};groups={};seen=set()
    for rows,g in data:
        for t,ids in g.items():
            assert not seen.intersection(ids)
            seen.update(ids)
            groups.setdefault(t,[]).extend(ids)
        for x in rows:
            pool.setdefault((x['tag'],x['task']),[]).append(x)
    merged=[]
    for (tag,t),items in pool.items():
        y=dict(tag=tag,task=t,family=items[0]['family'])
        for k in ('fix','harm','net','margin'):y[k]=np.concatenate([x[k] for x in items])
        assert len(y['fix'])==len(groups[t])
        merged.append(y)
    return merged,groups
def score(data,mn=1):
    rows,g=data;rows=[x for x in rows if min(sum(x['fix']),sum(x['harm']))>=mn]
    out={}
    for k in ('chance','margin'):
        cells=rows if k=='margin' else [dict(x,margin=np.zeros_like(x['net'])) for x in rows]
        result=compare(cells,g,'direction',.05/3)
        scores=np.array([v['delta'] for v in result['models'].values()])
        result.update(equal_tags=scores.mean(),**sign(scores))
        out[k]=result
    out['n']=len(rows)
    return out
def main():
    data={str(i):sample(i) for i in (50,52,54,55)}
    data['external']=join([data[i] for i in ['52','54','55']])
    out={n:score(v) for n,v in data.items()}
    out['dense_external']=score(data['external'],5)
    for k in ('chance','margin'):
        a,b=[out[n][k]['models'] for n in ('54','55')]
        common=sorted(set(a)&set(b))
        out['repeat_'+k]=dict(n=len(common),positive=[t for t in common if min(a[t]['delta'],b[t]['delta'])>1e-9])
    (R/'replication.json').write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':main()
