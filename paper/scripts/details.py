"""Replay stored S57 predictions to build task and checkpoint diagnostics. No inference."""
from bisect import bisect_right
from itertools import accumulate
from collections import defaultdict
from statistics import median, mean
from zipfile import ZipFile
from io import BytesIO
import gzip
import json
import sys, csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from make_figures import HERE, A, models, groups, names, data, main, test, save, signed, sensitivity, best, best_gain
tasks = ['mmlu','hellaswag','social','wino']
tags = [m["model"] for g in groups for m in models if m["family"] == g]
bycell=defaultdict(list)
raw_events=defaultdict(lambda:[0]*7)
skipped=[]
with np.load(A/'observations.npz',allow_pickle=False) as d:
    from data.component.replay import methods
    times,order,change,prob,correct=[d[k] for k in ('times','order','change','prob','correct')]
    for i,tag in enumerate(d['tags']):
        for j,t in enumerate(d['tasks']):
            task=t.rsplit('_',1)[0]
            m=raw_events[task]
            for a,b,q in zip(correct[i,j],change[i,j],prob[i,j]):
                k=3*int(float(q)<1.35*(1-float(q)))
                m[k]+=1
                m[k+1]+=int(b>0)
                m[k+2]+=int(b<0)
                m[6]+=int(a)
            tt=times[i,j]
            low,high=tt[:,0].max(),tt[:,-1].min()
            if low>high:
                skipped.append((tag,t))
                continue
            b=np.clip(tt[methods.index('Margin'),4],low,high)
            w=np.clip((b-tt[:,:-1])/np.diff(tt),0,1).repeat(8,axis=1)
            bycell[tag,task].append([float(100*(correct[i,j].sum()+change[i,j,order[i,j,l]]@w[l])/96) for l in (0,1)])
assert len(skipped)==3 and len(bycell)==88
cells={k: [mean(row[j] for row in rows) for j in (0,1)] for k,rows in bycell.items()}
delta={k:r-f for k,(r,f) in cells.items()}
for t in tags:
    assert abs(mean(delta[t,k] for k in tasks)-test['tags'][t])<1e-10
for k in tasks:
    assert abs(mean(delta[t,k] for t in tags)-test['tasks'][k])<1e-10
for j,k in enumerate(['risk','forecast']):
    assert abs(mean(pair[j] for pair in cells.values())-main['accuracy'][k])<1e-10
print('Omissions',skipped)
print('Gain counts by task',[(k,sum(delta[t,k]>1e-8 for t in tags)) for k in tasks])

def row(values):
    return ' & '.join(str(v) for v in values)+r' \\'
def fmt(x):
    return '$'+signed(x)+'$'
def table(name,rows):
    save("tables/"+name,rows+[r"\bottomrule"])
def bygroup(pieces):
    lines=[]
    for i,g in enumerate(groups):
        if i:lines.append(r'\midrule')
        for m in models:
            if m['family']==g:lines.append(row([names[m['model']],*pieces(m)]))
    return lines
def accuracies(pair):
    return [best(x,pair) for x in pair]

task_rows=[]
for k,title in zip(tasks,['MMLU','HellaSwag','Social IQa','WinoGrande XL']):
    pair=[mean(cells[t,k][j] for t in tags) for j in (0,1)]
    d=sensitivity[k]
    assert abs(pair[0]-pair[1]-d["mean"])<1e-10
    lo,hi=d["panel_ci95"]
    assert lo <= d["mean"] <= hi
    wins=sum(delta[t,k]>1e-8 for t in tags)
    losses=sum(delta[t,k]<-1e-8 for t in tags)
    task_rows.append(row([title,*accuracies(pair),fmt(d["mean"]),
                          "$["+signed(lo)+", "+signed(hi)+"]$",
                          f"{wins}/{losses}/{len(tags)-wins-losses}"]))
table("tasks",task_rows)
def profile(m):
    t=m['model']
    return [int(m['depth']),f"{float(m['fit_ms'])/1000:.2f}",sum(len(bycell[t,k]) for k in tasks),
            *accuracies([mean(cells[t,k][j] for k in tasks) for j in (0,1)]),
            fmt(test['tags'][t]),"$["+", ".join(map(signed,test["per_ci"][t]))+"]$"]
table('profiles',bygroup(profile))
def variants(m):
    values=[main['tests'][k+'-forecast']['tags'][m['model']] for k in ('content','mix','cross','platt','risk')]
    return [best_gain(v,values) for v in values]
table('checkpoints',bygroup(variants))
rows=[]
for k,title in zip(tasks,['MMLU','HellaSwag','Social IQa','WinoGrande XL']):
    a,b,c,d,e,f,early=raw_events[k]
    assert a+d==42240
    print(title,a,b,c,d,e,f,early)
    rows.append(row([title,early,a,b,c,d,e,f,fmt((b+e-c-f)/422.4)]))
table('queues',rows)
rows=[]
for k,title in [('first','Margin 32, run 1'),('primary','Margin 32, run 2'),('third','Margin 32, run 3'),('q16','Margin 16'),('q48','Margin 48'),('pair','Forecast 32'),('fixed','Quota 32')]:
    a=data[k]
    d=a['tests']['risk-forecast']
    rows.append(row([title,a['used'],f"{a['avg_cap_ms']:.2f}" if a['avg_cap_ms'] else r'\textemdash',
                    *[f"{a['mean_n'][m]:.2f}" for m in ('risk','forecast')],
                    fmt(d['mean']),'/'.join(map(str,d['counts']))]))
table('time',rows)
prof=json.loads((A/'platt.json').read_text())
rows=[]
for g,n in zip(groups,['Huginn related','Muon','LoopUS','Ouro','Inkling','Recursive SmolLM','LaughLM']):
    a,b=prof[g]
    rows.append(row([n,sum(m['family']==g for m in models),f'{a:.4f}',f'{b:.4f}',fmt(test['groups'][g]),fmt(test['leave_out'][g])]))
table('families',rows)
