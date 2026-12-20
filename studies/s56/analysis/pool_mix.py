"""Exploratory pooled accuracy with exactly the same measured Mix and Forecast policies."""
from evaluate56 import *
def main():
 spec=importlib.util.spec_from_file_location('r55',H/'s55/analysis/report.py')
 m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 old,g,models,_=m.load()
 new,gg,models2,_=load()
 assert sorted(models)==sorted(models2)
 assert not {x for a in g.values() for x in a}&{x for a in gg.values() for x in a}
 c=old+[dict(r,task=r['task'][:-1]+str(int(r['task'][-1])+4)) for r in new]
 assert len({x['task'] for x in c})==40
 data={}
 for mode,keys in [('common',['mix-forecast','mix-margin']),('pair',PRIMARY),('fixed',PRIMARY)]:
    z=run(c,mode=mode,keys=keys,heavy=True,seed=5655)[0]
    data[mode]=z
    v=z['tests']['mix-forecast']
    print(mode,v['mean'],v['ci95'],v['counts'],v['joint95'])
 x=run(old,keys=PRIMARY)[0]['tests']['mix-forecast'];y=run(new,keys=PRIMARY)[0]['tests']['mix-forecast']
 data['consistent']=sorted(k for k in set(x['tags'])&set(y['tags']) if min(x['tags'][k],y['tags'][k])>1e-9)
 (R/'pooled_mix.json').write_text(json.dumps(data,indent=2,allow_nan=False))
if __name__=='__main__':main()
