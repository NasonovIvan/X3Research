"""Re-estimate full and ablated calibrators from the same historical transitions."""
import numpy as np,json
from pathlib import Path
root=Path(__file__).resolve().parent
f=json.loads((root/'heads.json').read_text())
d=np.load(root/'calibration.npz',allow_pickle=False)
assert len(d['repair'])==9134 and (d['instability']>0).all()
np.testing.assert_array_equal(d['score_no_option'],.5*(1+d['forecast']/d['instability']))
np.testing.assert_array_equal(d['group'],[f['family'][t] for t in d['model']])
assert len(f['params'])==7
for group,info in f['params'].items():
    i=d['group']!=group
    assert np.array_equal(i,np.isin(d['model'],info['sources']))
    y=d['repair'][i].astype(float)
    for name,key in [('platt','score'),('no_option','score_no_option')]:
        p=d[key][i].astype(float).clip(1e-6,1-1e-6)
        x=np.stack([np.ones_like(p),np.log(p)-np.log(1-p)],1)
        b=np.array([0.,1.])
        for _ in range(25):
            q=1/(1+np.exp(-np.clip(x@b,-30,30)))
            b+=np.linalg.solve(x.T@((q*(1-q))[:,None]*x)+np.eye(2)*1e-6,x.T@(y-q))
        assert b[1]>0
        np.testing.assert_allclose(b,info[name],atol=1e-8,rtol=0)
        print(group,name,len(y),*b)
