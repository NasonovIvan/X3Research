"""Reproduce the 64 highest-priority positions of Algorithm 1 for every initial batch."""
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]/'data'
d=np.load(root/'component'/'observations.npz')
F,H,T=np.moveaxis(np.load(root/'option_scores.npz')['scores'],-1,0)
p=d['prob']
def rank(x):
    positions=np.argsort(np.argsort(x,kind='stable'),axis=-1)
    return positions.astype('f')*np.float32(1/(x.shape[-1]-1))
base=rank(F-H)+rank(T)
np.testing.assert_array_equal(base,d['rank_sum'])
score=base-np.float32(2)*(p<np.float32(1.35)*(np.float32(1)-p))
idx=d['methods'].tolist().index('RFR')
np.testing.assert_array_equal(np.argsort(-score,kind='stable')[...,:64],d['order'][:,:,idx])
print('All 1,760 RFR prefixes verified at 64 positions.')
