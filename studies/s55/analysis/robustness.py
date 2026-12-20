"""Exploratory paired panel resampling, independent of fine-grained question bootstrap."""
from evaluate55 import *
def prior(n):
    spec=importlib.util.spec_from_file_location('r'+str(n),H/f's{n}/analysis/report.py')
    old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    return old.load()
def historical(cells):
    rows,_,_=timed(cells)
    vals={}
    for k in sorted(set(c['tag'] for c in cells)):
        group={}
        for (tag,p),(c,o,v) in rows.items():
            if tag==k:
                group.setdefault(p[:-2],[]).append((o['content'].answer-o['margin'].answer).mean()*100)
        vals[k]=float(np.mean([np.mean(t) for t in group.values()]))
    return dict(tags=vals,mean=np.mean(list(vals.values())),**sign(np.array(list(vals.values()))))
def panel(cells,key):
    # Re-draw entire 96-question batches, i.e. resample also the ranking context.
    rows,_,_=timed(cells)
    tags=sorted({c['tag'] for c in cells});ps=sorted({c['task'] for c in cells})
    tags=[k for k in tags if all((k,p) in rows for p in ps)]
    a,b=key.split('-')
    def pair(k,p):
        c,o,v=rows[k,p]
        return 100*(o[a].answer-o[b].answer).mean()
    arr=np.array([[pair(k,p) for p in ps] for k in tags])
    rng=np.random.default_rng(9001)
    w=rng.multinomial(4,[.25]*4,size=(B,4)).reshape(B,16)/16
    return dict(mean=arr.mean(),n=len(tags),ci95=ci(w@arr.mean(0)),ci3=ci(w@arr.mean(0),3))
def timing_agree(result,key):
    rep=[result[s]['tests'][key] for s in ('first','primary','third')]
    tags=sorted(set.intersection(*[set(r['tags']) for r in rep]))
    d=np.array([[x['tags'][k] for k in tags] for x in rep])
    return dict(all_pos=[k for k in tags if all(x['tags'][k]>1e-9 for x in rep)],n=len(tags),mean=d.mean(),**sign(d.mean(0)))
def main():
    cells,g,models,meta=load()
    result=base.read(R/'results.json')
    out=dict(panel={k:panel(cells,k) for k in PRIMARY},timing={k:timing_agree(result,k) for k in PRIMARY})
    old={str(n):historical(prior(n)[0]) for n in (50,52,54)}
    old['55']=historical(cells);out['history']=old
    out['by_model']={k:[n for n in old if old[n]['tags'][k]>1e-9] for k in models}
    out['marginal_changes']={k:dict(fix=sum(int(c['fix'].sum()) for c in cells if c['tag']==k),harm=sum(int(c['harm'].sum()) for c in cells if c['tag']==k)) for k in models}
    (R/'robustness.json').write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':main()
