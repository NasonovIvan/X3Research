"""Descriptive deletion of one weight group, holding all fits and predictions fixed."""
from pathlib import Path
import csv
import numpy as np

root = Path(__file__).resolve().parent
packaged = root.name == 'scripts'
if packaged:
    root = root.parent
    main = root/'data/fresh'
    control = root/'data/options'
    output = root/'data/figures'
else:
    main = root.parent/'real/h100/series82/analysis'
    control = root/'option_data'
    output = root/'revision_data'

names = {'all':'None', 'huginn_related':'Huginn-related', 'ink':'Inkling',
         'loopus':'LoopUS', 'muon':'Muon', 'ouro':'Ouro', 'recsmol':'Recursive SmolLM', 'small':'LaughLM'}
with np.load(main/'observations.npz', allow_pickle=False) as x:
    groups, models, batches = x['family'], x['models'], x['tasks']
    labels = np.array([s.rsplit('_',1)[0] for s in batches])
    early, late = x['correct'][:,:,0].astype(float), x['correct'][:,:,-1].astype(float)
    ranks = x['ranks'][:,:,1]
    times = x['timings'][:,:,1].cumsum(-1)[...,1:]
    lo, hi = times[...,0].max(-1), times[...,-1].min(-1)
    target = np.clip(times[:,:,2,4], lo, hi)
    keep = lo<=hi
    assert (keep[:,labels!='cosmos'].sum(), keep[:,labels=='cosmos'].sum()) == (1756,440)
    assert np.all(np.diff(times,axis=-1)>0)
    # Quota randomization is shared within a block of eight positions.
    weights = np.clip((target[:,:,None,None]-times[...,:-1])/np.diff(times,axis=-1),0,1)
    take = np.take_along_axis(weights, np.minimum(ranks//8,7), axis=-1)
    take[ranks>=64] = 0
    acc = np.mean(early[:,:,None]+take*(late-early)[:,:,None],axis=-1)*100
    acc[~keep] = np.nan
    # Method order is RFR, Top-1, Margin, Forecast, Mix, DirectGain.
    gaps = acc[:,:,[0]] - acc[:,:,[1,4,5]]

with np.load(control/'observations.npz',allow_pickle=False) as x:
    for key,ref in [('models',models),('groups',groups),('tasks',batches)]:
        np.testing.assert_array_equal(x[key],ref)
    early,late = x['correct'][:,:,0],x['correct'][:,:,1]
    selected = np.argsort(x['orders'][:,:,:2],axis=-1)<32
    correct = np.where(selected,late[:,:,None],early[:,:,None])
    contrast = correct.mean(-1)*100
    delta = contrast[:,:,0]-contrast[:,:,1]
assert set(groups)==set(names)-{'all'}
cols=[]
for mask in [labels!='cosmos',labels=='cosmos']:
    taskmeans=[]
    for task in sorted(set(labels[mask])):
        sub=labels==task
        taskmeans.append(np.c_[np.nanmean(gaps[:,sub],axis=1),delta[:,sub].mean(1)])
    cols.append(np.mean(taskmeans,axis=0))
effects=np.hstack(cols)
assert np.isfinite(effects).all()
tex=[]
with (output/'leave_groups.csv').open('w',newline='') as fp:
    writer=csv.writer(fp)
    writer.writerow(['excluded','checkpoints']+[p+'_'+m for p in ['four','cosmos'] for m in ['top1','mix','directgain','contrast32']])
    for key,label in names.items():
        subset=groups!=key
        row=effects[subset].mean(0)
        writer.writerow([key,subset.sum(),*row])
        tex.append(' & '.join([label,str(subset.sum())]+[f'${a:+.3f}$' for a in row])+r'\\')
        if key=='all':tex.append(r'\midrule')
(root/'tables/leave_groups.tex').write_text('\n'.join(tex+[r"\bottomrule"])+'\n')

# Compare the two fits on identical transition sets.
import json
with np.load(root/'experiment/calibration.npz',allow_pickle=False) as history:
    group=history['group']
    repair=history['repair']
heads=json.loads((root/'experiment/heads.json').read_text())
rows=[]
with (output/'paired_calibration.csv').open('w',newline='') as fp:
    writer=csv.writer(fp)
    writer.writerow(['excluded','events','repairs','damage','alpha','beta','control_alpha','control_beta'])
    for k,name in names.items():
        if k=='all':continue
        mask=group!=k
        n=mask.sum()
        counts=[n,repair[mask].sum(),n-repair[mask].sum()]
        params=heads['params'][k]
        values=[*params['platt'],*params['no_option']]
        writer.writerow([k,*counts,*values])
        rows.append(' & '.join([name,*[f'{v:,}' for v in counts],*[f'{v:.4f}' for v in values]])+r'\\')
(root/'tables/paired_calibration.tex').write_text('\n'.join(rows+[r'\bottomrule'])+'\n')
