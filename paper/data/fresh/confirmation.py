"""Fresh-panel tables and the descriptive Direct decomposition. Run with NumPy."""
from pathlib import Path
import csv, json, hashlib, sys
import numpy as np
root=Path(__file__).resolve().parent
d=root
(root.parents[1]/'tables').mkdir(exist_ok=True)
j=json.loads((d/'results.json').read_text())
assert j['verified'] and j['models']==22 and j['bootstrap']==10000
p=j['main']['panels']
def csvrows(f):
    with (d/(f+'.csv')).open() as h:return list(csv.DictReader(h))
if (d/'integrity.json').exists():
    i=json.loads((d/'integrity.json').read_text())
    assert i['verified'] and i['n_discrepancies']==0 and i['replay']=='passed'
    assert hashlib.sha256((d/'cpu.zip').read_bytes()).hexdigest()==i['cpu_sha256']
def write(name,rows):
    (root.parents[1]/'tables'/(name+'.tex')).write_text('\n'.join(' & '.join(x)+r' \\' if isinstance(x,list) else x for x in rows)+'\n'+r'\bottomrule'+'\n')
def v(x):return '$%+.3f$'%x
def gap(g):return r'$%+.3f\;[%+.3f,%+.3f]$'%(g['pp'],*g['ci'])
def pair(x):return '$[%+.3f,%+.3f]$'%tuple(x)
names={'risk':'RFR','top1':'Top-1','margin':'Margin','forecast':'Forecast','mix':'Mix','gain_ridge':'DirectGain','early':'Early','direct':'Direct','full':'Full'}
for sheet in ['models','groups','tasks']:
    records=csvrows(sheet)
    for policy in names:
        a=[r for r in records if r['mode']=='main' and r['method']==policy and (r['slice'].startswith('A/') if sheet!='tasks' else r['slice']!='cosmos')]
        assert len(a)==dict(models=22,groups=7,tasks=4)[sheet]
        for metric in ('accuracy','repairs','harms','ms','quota'):
            assert abs(np.average([float(r[metric]) for r in a],weights=[float(r['models']) for r in a])-p['A']['methods'][policy][metric])<1e-8
support={(r['model'],r['batch']):float(r['budget']) for r in csvrows('support') if r['mode']=='main' and r['budget']}
assert len(support)==2196 and j['main']['shifted']==1
n=0
for r in csvrows('timing'):
    key=r['model'],r['batch']
    if key in support and r['repeat']=='2' and r['forward_ms']:
        assert abs(float(r['total_ms'])-support[key])<1e-8
        n+=1
assert n==2196*6
s=csvrows('setup')
print('setup seconds',np.median([[sum(float(r[k]) for k in cols)/1000 for cols in [('forward','setup','probe'),('forward','probe'),('gain',)]] for r in s],axis=0))
for key,t in [('A','confirm'),('B1','external')]:
    rows=[]
    for m in names:
        if m=='early':rows.append(r'\midrule')
        a=p[key]['methods'][m]
        acc=f"{a['accuracy']:.4f}"
        if m=='risk':acc=r'\textbf{'+acc+'}'
        rows.append([names[m],acc,*[f'{a[k]:.{l}f}' for k,l in [('quota',2),('repairs',3),('harms',3),('ms',2)]],f"{a['within']*100:.1f}",gap(p[key]['gaps'][m]) if m!='risk' else r'$\cdot$'])
    write(t,rows)
z=np.load(d/'observations.npz',allow_pickle=False)
tasks=np.array([t.rsplit('_',1)[0] for t in z['tasks']])
times=z['timings'][:,:,1].cumsum(-1)[...,1:]
lo=times[...,0].max(-1);hi=times[...,-1].min(-1)
B=np.clip(times[:,:,2,4],lo,hi)
weights=np.clip((B[...,None]-times[:,:,0,:-1])/np.diff(times[:,:,0],axis=2),0,1)
take=np.take_along_axis(weights,np.minimum(z['ranks'][:,:,1,0]//8,7),2)*(z['ranks'][:,:,1,0]<64)
a,c,b=z['correct'].astype(float).transpose(2,0,1,3)
diff=100*(a+take*(b-a)-c)
rows=[]
for t,name in zip(['hellaswag','social','wino','mmlu','cosmos'],['HellaSwag','Social IQa','WinoGrande','MMLU','Cosmos QA']):
    avg=lambda x:np.nanmean(np.where((lo<=hi)&(tasks==t),x.mean(-1),np.nan),1).mean()
    g=p[t]['gaps'];outside=avg(diff*z['outside'])
    assert abs(avg(diff)-g['direct']['pp'])<1e-8
    rows.append([name,v(g['top1']['pp']),v(g['gain_ridge']['pp']),gap(g['direct']),v(avg(diff)-outside),v(outside)])
    print(t,rows[-1])
write('direct_split',rows)
rows=[]
for panel in ['A','B1']:
    for m in ['top1','gain_ridge','mix','direct']:
        g=p[panel]['gaps'][m]
        rows.append(['Four tasks' if panel=='A' else 'Cosmos QA',names[m],f"{g['wins']}/{g['losses']}/{g['ties']}",pair(g['joint']),pair(g['batches']),gap(p[panel+'_without_ink_ouro']['gaps'][m])])
        print(rows[-1])
    rows.append(r'\midrule')
write('robust',rows[:-1])
for k in ['A','A1','A2','B1']:
    print(k,j['main']['absolute_all'][k]['events'],p[k]['methods']['direct']['outside_ab_pct'])
print('full sets',j['main']['absolute_all']['A'])
# Post hoc local-only comparisons with the same active cells and fixed rankings.
def router(l):
    w=np.clip((B[...,None]-times[:,:,l,:-1])/np.diff(times[:,:,l],axis=2),0,1)
    rank=z['ranks'][:,:,1,l]
    return a+(b-a)*np.take_along_axis(w,np.minimum(rank//8,7),2)*(rank<64)
score={l:router(l) for l in [0,1,4,5]}
# Resample each batch once for all models and contrasts. Average over models
# before the draws because the shared question weights enter linearly.
delta=100*np.stack([score[0]-score[1],score[4]-score[1],score[4]-score[5]],axis=-1)
rng=np.random.default_rng(5709)
draws={}
for t in sorted(set(tasks)):
    valid=(tasks==t)&(lo<=hi)
    mat=np.zeros((10000,3))
    for h in np.flatnonzero(tasks==t):
        x=(delta[:,h]*((valid[:,h]/valid.sum(1))[:,None,None])).mean(0)
        mat+=rng.multinomial(96,np.ones(96)/96,size=10000)@x/96
    rng.multinomial(20,np.ones(20)/20,size=10000)
    draws[t]=mat
for k,ss in [('A',['hellaswag','social','wino','mmlu']),('B1',['cosmos'])]:
    ci=np.percentile(np.mean([draws[t] for t in ss],0),[2.5,97.5],axis=0).T
    assert np.allclose(ci[0],p[k]['gaps']['top1']['ci'],rtol=0,atol=1e-8)
    for idx,which in enumerate(['top1','gain_ridge'],1):
        print(k,'Mix minus',which,p[k]['gaps'][which]['pp']-p[k]['gaps']['mix']['pp'],ci[idx])
labels={'hs': 'IFM Huginn S linear', 'huginn': 'Huginn 0125', 'ink': 'Inkling-2-Mini', 'llama': 'Recurrent Llama 3.2 1B', 'loopq': 'Qwen3 1.7B LoopUS', 'loopt': 'TinyLlama v1.1 LoopUS', 'm055': 'Muon 0.5x3.5', 'm161': 'Muon 1.3x6.1', 'm290': 'Muon 2.2x9.0', 'muon': 'Muon 2.3x6.0', 'mortho': 'IFM Huginn M orthoinj', 'mpar': 'IFM Huginn M Parcae', 'ps': 'IFM Huginn S Parcae', 'ortho': 'IFM Huginn S orthoinj', 'olmo': 'Recurrent OLMo 2 0425', 'parsmall': 'Parcae 140M', 'ouro': 'Ouro 1.4B', 'ouro26': 'Ouro 2.6B', 'think': 'Ouro 1.4B Thinking', 'think26': 'Ouro 2.6B Thinking', 'small': 'LaughLM 135M pilot', 'recsmol': 'Recursive SmolLM rec4'}
r={(row['slice'],row['method']):row for row in csvrows('models') if row['mode']=='main'}
rows=[]
for m,f in sorted(zip(z['models'],z['family']),key=lambda x: (['huginn_related','muon','loopus','ouro','ink','recsmol','small'].index(x[1]),x[0])):
    def value(panel,key,field='risk_minus'):return float(r[panel+'/'+m,key][field])
    def delta(panel,key):
        x=value(panel,key)
        return v(x) if abs(x)>1e-8 else '0.000'
    fit=next(row for row in s if row['model']==m)
    rows.append([labels[m],'%.2f'%(sum(float(fit[c]) for c in ('forward','setup','probe'))/1000),'%.3f'%value('A','risk','accuracy'),*[delta('A',k) for k in ['top1','gain_ridge','direct']],delta('B1','top1')])
write('fresh_models',rows)
