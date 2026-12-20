"""Descriptive decomposition at a common volume, plus development→test repetition."""
from evaluate55 import *
def quota(rows,pilot=False):
    out={}
    for c in rows:
        f=c['forecasts'];n=c['tag']
        def rank(v):return np.argsort(np.argsort(v,kind='stable'),kind='stable')/95.
        s=.5*(rank(f['content'])+rank(f['instability'])) if pilot else f['mix']
        y=c['fix'].astype(float)-c['harm']
        def benefit(v):return y[np.argsort(-np.array(v),kind='stable')[:32]].sum()
        out.setdefault(n,[]).append((benefit(s)-benefit(f['margin']))*100/96)
    return {k:np.mean(v) for k,v in sorted(out.items())}
def main():
    c,g,models,_=load();old=old_load()[0]
    dev=quota(old,True);test=quota(c)
    res=base.read(R/'results.json')
    v=res['quota']['tests']['mix-margin']['tags']
    for k in v:assert abs(test[k]-v[k])<1e-8
    out=dict(development=dev,fresh=test,both_positive=[k for k in v if min(dev[k],test[k])>1e-9])
    rows,_,_=timed(c);assert len(rows)==352
    for m in ['mix','content']:
        parts=[]
        for (k,t),(x,o,cap) in sorted(rows.items()):
            # Interpolate margin at the same expected number of continuation chunks as m.
            j=o[m].n/8;lo=int(j);hi=min(lo+1,8);p=j-lo
            a=x['runs'][1]['margin'].answers
            eq=(1-p)*a[lo]+p*a[hi]
            parts.append([np.mean(o[m].answer-eq),np.mean(eq-o['margin'].answer)])
        order,volume=np.mean(parts,0)*100
        assert abs(order+volume-res['primary']['tests'][m+'-margin']['mean'])<1e-8
        out[m]=dict(order=order,volume=volume)
    (R/'mechanism.json').write_text(json.dumps(out,indent=2))
    print(out['both_positive'],out['mix'],out['content'])
if __name__=='__main__':main()
