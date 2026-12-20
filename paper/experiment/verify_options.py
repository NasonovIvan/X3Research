"""Check the supplied float32 ranking keys and recompute the primary paired count."""
from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parent.parent/'data/options/observations.npz'
if not p.exists():p=p.parents[2]/'option_data/observations.npz'
with np.load(p,allow_pickle=False) as d:
    scores=d['scores']
    order=d['orders']
    assert scores.dtype==np.float32 and scores.shape==(22,100,3,96)
    assert np.isfinite(scores).all()
    np.testing.assert_array_equal(np.argsort(-scores,axis=-1,kind='stable'),order)
    a,b=d['correct'].astype(bool).transpose(2,0,1,3)
    subset=np.array([not t.startswith('cosmos_') for t in d['tasks']])
    assert subset.sum()==80
    take=(np.argsort(order[:,:,:2],axis=-1)<32)
    result=np.where(take,b[:,:,None],a[:,:,None])[:,subset]
    count=lambda arr:arr.sum((0,1,3))
    early=a[:,subset,None]
    totals=count(result)
    repair=count(result & ~early)
    damage=count(~result & early)
    np.testing.assert_array_equal(totals,[71948,71679])
    np.testing.assert_array_equal(repair,[4953,5151])
    np.testing.assert_array_equal(damage,[3525,3992])
    print("All 6600 orders agree. Extra correct answers:",totals[0]-totals[1])
