"""Descriptive control. Measure a label-neutral instability ranking on actual sign pairs."""
from replication import *
def main():
    out={}
    for k in (47,49):
        cs,g=prepare(k)
        out[k]={}
        for c in cs:c['net']=c['instability']
        for n in (1,5):
            s=[r for r in cs if min(r['fix'].sum(),r['harm'].sum())>=n]
            q=compare([dict(r,margin=r['chance']) for r in s],g,'direction')
            b=compare(s,g,'direction')
            out[k][n]={'chance':q,'margin':b}
            print(k,n,len(s),len(q['models']),sum(t['delta']>0 for t in q['models'].values()),q['overall'],b['overall'])
    (R/'event_sign.json').write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':main()
