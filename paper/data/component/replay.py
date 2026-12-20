"""Reproduce the matched-time table and paired intervals from the archived run."""
from pathlib import Path
import numpy as np

methods=['RFR','Forecast','Intensity','Margin','Entropy','Cross','Mix','Platt','Gain']

def budget_profile(data,table):
    """Descriptive analysis on the same supported batches as Table 17b."""
    t=data['times']
    order,change=data['order'],data['change']
    left,right=t[...,0].max(axis=2),t[...,-1].min(axis=2)
    use=left<=right
    weight=use*20/use.reshape(22,4,20).sum(axis=2).repeat(20,axis=1)
    def average(x):
        return (weight*x).mean()
    full=average(change.mean(-1))*100
    early=average(data['correct'].mean(-1))*100
    print(f'Early {early:.6f}  Continue all {early+full:.6f}  Full gain {full:.6f} pp')
    series={m:[] for m in ['RFR','Mix','Forecast','Margin']}
    primary={}
    for m in series:
        i=methods.index(m)
        outcomes=np.take_along_axis(change,order[:,:,i],axis=2)
        for j in range(1,9):
            b=np.clip(t[:,:,methods.index('Margin'),j],left,right)
            prob=np.clip((b[...,None]-t[:,:,i,:-1])/np.diff(t[:,:,i],axis=-1),0,1)
            picked=outcomes*prob.repeat(8,axis=-1)
            gain=average(picked.sum(-1)/96)*100
            series[m].append((b[use].mean(),gain))
            if j==4:
                np.testing.assert_allclose(early+gain,table[i,0],atol=1e-10,rtol=0)
                primary[m]=(100*average(prob.sum(-1)/12),100*gain/full)
                print(f'{m}: continued {primary[m][0]:.4f}%   net gain {gain:.6f} pp   recovered {primary[m][1]:.4f}%')
                if m=='RFR':
                    num=(picked.sum(-1)/96*weight).mean(0)
                    chosen=np.zeros_like(change,dtype=float)
                    np.put_along_axis(chosen,order[:,:,i],picked,axis=2)
                    pair=np.stack((chosen,change),axis=-1)*weight[:,:,None,None]
                    pair=pair.mean(0).reshape(7680,2)
                    np.testing.assert_allclose(num,pair[:,0].reshape(80,96).mean(1))
    # Ratio of the two means in each paired bootstrap draw, using Table 17b sampling.
    rng=np.random.default_rng(5709)
    draws=np.concatenate([rng.multinomial(96,np.ones(96)/96,size=(100,80)).reshape(100,-1)@pair
                          for _ in range(100)])
    assert np.all(draws[:,1]>0)
    ci=np.quantile(draws[:,0]/draws[:,1]*100,[.025,.975])
    print('Paired 95% interval for RFR net gain share',ci)
    # At equal quotas every batch is usable, including those outside common timing support.
    damage=[]
    for m in ['RFR','Mix']:
        a=np.take_along_axis(change,order[:,:,methods.index(m),:32],axis=2)
        damage.append((a<0).sum(axis=(1,2)))
        print('Quota 32',m,'repairs',int((a>0).sum()),'damage',int((a<0).sum()))
    print('RFR damage lower/same/higher',*(int(c.sum()) for c in
          (damage[0]<damage[1],damage[0]==damage[1],damage[0]>damage[1])))
    return series,primary,full



def threshold_profile(data):
    p, rank, change = data['prob'], data['rank_sum'], data['change']
    names, stored = data['methods'].tolist(), data['order']
    assert change.shape == (22, 80, 96) and set(np.unique(change)) == {-1, 0, 1}
    orders = {name: stored[:, :, names.index(name)] for name in ('Forecast', 'Mix', 'Intensity', 'Platt', 'Gain')}
    np.testing.assert_array_equal(np.argsort(-rank, kind='stable')[..., :64], orders['Mix'])
    for odds in (1.0, 1.15, 1.25, 1.35, 1.45, 1.55, 1.75):
        priority = rank-np.float32(2)*(p < np.float32(odds)*(np.float32(1)-p))
        orders[f'{odds:.2f}'] = np.argsort(-priority, kind='stable')[..., :64]
    np.testing.assert_array_equal(orders['1.35'], stored[:, :, names.index('RFR')])
    print("Fixed quotas, all 1760 batches. Gain over early (pp). Random is an expectation.")
    print("quota policy repairs damage net gain_pp")
    for k in (16, 32, 48):
        for name, order in {**orders, "random": None}.items():
            if order is None:
                fix, harm = [(change == label).sum() * k/96 for label in (1, -1)]
            else:
                y = np.take_along_axis(change, order[..., :k], axis=-1)
                fix, harm = (y == 1).sum(), (y == -1).sum()
            print(k, name, f'{fix:g}', f'{harm:g}', f'{fix-harm:g}', f'{100*(fix-harm)/change.size:.5f}')

def calculate(data):
    assert data['methods'].tolist()==methods
    assert data['tasks'].tolist()==[f'{t}_{j:02}' for t in ('hellaswag','mmlu','social','wino') for j in range(20)]
    times,order,change=data['times'],data['order'],data['change']
    assert times.shape==(22,80,9,9) and np.all(np.diff(times,axis=-1)>0)
    # Verify the priority step using only pre-continuation information.
    p,score=data['prob'],data['rank_sum']
    priority=score-np.float32(2)*(p<np.float32(1.35)*(np.float32(1)-p))
    for k,s in [(0,priority),(6,score)]:
        np.testing.assert_array_equal(np.argsort(-s,axis=-1,kind='stable')[...,:64],order[:,:,k])
    lo=times[...,0].max(axis=2)
    hi=times[...,-1].min(axis=2)
    used=lo<=hi
    budget=np.clip(times[:,:,3,4],lo,hi)
    assert used.sum()==1757
    print(f'{used.sum()} batches, mean time {budget[used].mean():.2f} ms')
    # One weight per recorded block of eight, clipped to zero or one
    # outside the block containing the target. Excluded cells have zero weight.
    w=np.clip((budget[:,:,None,None]-times[...,:-1])/np.diff(times,axis=-1),0,1)
    w*=used[:,:,None,None]
    selection=np.zeros((22,80,9,96))
    np.put_along_axis(selection,order,w.repeat(8,axis=-1),axis=-1)
    n=selection.sum(axis=3)[used].mean(axis=0)
    # Balance the four tasks inside each checkpoint even for missing batches.
    denom=used.reshape(22,4,20).sum(axis=2).repeat(20,axis=1)
    scale=(used*20/denom)[:,:,None,None]
    gain=selection*change[:,:,None,:]
    acc=(data['correct'][:,:,None,:]+gain)*scale*100
    def avg(a):
        return a.mean(axis=(0,1,3))
    table=np.column_stack([avg(acc),n,avg(np.maximum(gain,0)*scale)*100,avg(np.maximum(-gain,0)*scale)*100])
    # Paired sampling. Linearity permits averaging checkpoints before resampling.
    delta=(acc[:,:,:1,:]-acc).mean(axis=0).transpose(0,2,1).reshape(7680,9)
    rng=np.random.default_rng(5709)
    draws=[]
    for _ in range(100):
        weights=rng.multinomial(96,np.ones(96)/96,size=(100,80)).reshape(100,-1)
        draws.append(weights@delta/7680)
    ci=np.quantile(np.concatenate(draws),[.025,.975,.005,.995],axis=0).T
    print("Policy        Acc(%)   Steps   Repair   Damage    Diff(pp)    95% CI")
    for name,row,d,bounds in zip(methods,table,delta.mean(axis=0),ci):
        print(f'{name:11} {row[0]:8.4f} {row[1]:7.2f} {row[2]:8.3f} {row[3]:8.3f}  '+
              ('  --' if name=='RFR' else f'{d:+8.3f}   [{bounds[0]:+.3f},{bounds[1]:+.3f}]'))
    print(f'RFR vs Forecast, 99% interval (five comparisons) [{ci[1,2]:+.3f},{ci[1,3]:+.3f}]')
    budget_profile(data,table)
    return table,ci

if __name__=='__main__':
    with np.load(Path(__file__).with_name('observations.npz'),allow_pickle=False) as data:
        calculate(data)
        threshold_profile(data)
