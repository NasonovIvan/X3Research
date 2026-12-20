"""Secondary S47 conditional ranking applied unchanged to two independent evaluation panels."""
from report import *
from events import compare
import importlib.util
def series47():
    spec=importlib.util.spec_from_file_location('r47',H/'s47/analysis/report.py')
    r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
    return r.load()
def prepare(k):
    cs,groups,m,_=series47() if k==47 else load()
    for c in cs:
        event=c['pfix']+c['pharm'] if k==47 else np.asarray(c['forecasts']['instability'])
        c['net']=.5*(1+np.asarray(c['forecasts']['forecast'])/np.maximum(event,1e-10))
        c['instability']=event
        c['entropy']=np.asarray(c['forecasts']['entropy'])
        c['chance']=np.zeros_like(event)
        c['policy']=np.asarray(c['forecasts']['forecast'])
        c['margin0']=c['margin']
    return cs,groups
def score(cs,g,required):
    sel=[c for c in cs if min(c['fix'].sum(),c['harm'].sum())>=required]
    out={}
    for m in ['chance','margin0','entropy','instability','policy']:
        out[m]=compare([dict(c,margin=c[m]) for c in sel],g,'direction')
    return dict(cells=len(sel),models=len(out['chance']['models']),scores=out)
def main():
    a,ga=prepare(47);b,gb=prepare(49)
    assert not {j for v in ga.values() for j in v}&{j for v in gb.values() for j in v}
    all_cells=[]
    for c in a:
        d=next(x for x in b if c['tag']==x['tag'] and c['task']==x['task'])
        all_cells.append(dict(c,**{k:np.r_[c[k],d[k]] for k in ['fix','harm','net','chance','margin0','entropy','instability','policy']}))
    g={k:ga[k]+gb[k] for k in ga}
    out={}
    for name,cs,groups in [('S47',a,ga),('S49',b,gb),('both',all_cells,g)]:
        out[name]={}
        for n in (1,5):
            item=score(cs,groups,n)
            out[name][n]=item
            print(name,n,item['cells'],item['models'],*[tuple(round(t,4) for t in (x['overall']['delta'],*x['overall']['interval'])) for key,x in item['scores'].items() if key in ['chance','margin0','instability']])
    (R/'replication.json').write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':main()
