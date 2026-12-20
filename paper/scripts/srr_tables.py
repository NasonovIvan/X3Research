"""Recompute the signed-rescue comparison and typeset the three linked tables."""
from pathlib import Path
import hashlib, json, sys
import numpy as np

root=Path(__file__).resolve().parent
portable=root.name=='scripts'
if portable:root=root.parent
data=root/('data/srr' if portable else 'srr_data')
joint=root/('data/joint' if portable else 'joint_data')/'repeat/observations.npz'
sys.path.insert(0,str(data))
from replay import run
from validate_replay import verify

checks=json.loads((data/'checksums.json').read_text())
for name,expected in checks.items():
    if name!='results.json':
        assert hashlib.sha256((data/name).read_bytes()).hexdigest()==expected,name
with np.load(joint,allow_pickle=False) as base, np.load(data/'observations.npz',allow_pickle=False) as obs:
    for key in ['models','family']:
        np.testing.assert_array_equal(base[key],obs[key])
    np.testing.assert_array_equal([x.rsplit('_',1)[0] for x in base['tasks']],obs['task'])
    for k,i in [('early',0),('late',2)]:
        np.testing.assert_array_equal(base['correct'][:,:,i],obs[k])
    np.testing.assert_array_equal(base['ranks'][:,:,1][:,:,[0,4,5,1]],obs['ranks'])
results=run(data)
assert verify(data)
s=results['slices']
assert results['k']==32 and results['seed']==42 and results['draws']==10000
assert s['A']['gaps']['RFR']['net_questions']==732 and s['B1']['gaps']['RFR']['net_questions']==426
for name,item in s.items():
    for method,gap in item['gaps'].items():
        a,b=[item['methods'][j] for j in (method,'SRR')]
        assert a['hits']-b['hits']==gap['net_questions']
        assert np.isclose(gap['pp'],a['accuracy']-b['accuracy'])
def save(name,lines):
    (root/'tables'/(name+'.tex')).write_text('\n'.join(lines+[r'\bottomrule'])+'\n')
def fmt(x):
    return f'{x:+.3f}' if abs(x)>=.0005 else '0.000'
def interval(pair):
    return '$['+','.join(map(fmt,pair))+']$'
def row(cells):
    return ' & '.join(cells)+r' \\'
tasks={'HellaSwag':'A/hellaswag','Social IQa':'A/social','WinoGrande':'A/wino','MMLU':'A/mmlu','Cosmos QA':'B1'}
lines=[]
for line in (root/'tables/direct_split.tex').read_text().splitlines():
    if ' & ' in line:
        cells=line.split(' & ')
        assert len(cells)==6
        g=s[tasks[cells[0]]]['gaps']['RFR']
        cells.insert(3,'$'+fmt(g['pp'])+'$')
        lines.append(' & '.join(cells))
assert len(lines)==5
save('srr_tasks',lines)
lines=[]
for m in ['RFR','Mix','DirectGain','Top-1','SRR','Early','Full']:
    if m=='Early':lines.append(r'\midrule')
    vals=[{'SRR':'SRR (adapted)','RFR':'RFR (ours)','Mix':'Mix (ours)'}.get(m,m)]
    for key in ['A','B1']:
        a=s[key]['methods'][m]
        acc=f"{a['accuracy']:.3f}"
        if m=='RFR':acc=r'\textbf{'+acc+'}'
        vals += [acc,f"{a['hits']:,}",f"{a['n_repairs']:,}",f"{a['n_harms']:,}"]
    lines.append(row(vals))
save('srr_counts',lines)
lines=[]
for title,key in [('Four tasks','A'),*tasks.items(),('Four tasks (17)','A/without_ink_ouro'),('Cosmos QA (17)','B1/without_ink_ouro')]:
    if key in ['A/hellaswag','B1','A/without_ink_ouro']:lines.append(r'\midrule')
    g,b=[s[key]['gaps'][m] for m in ['RFR','Mix']]
    lines.append(row([title,'$'+fmt(g['pp'])+'$',interval(g['ci']),interval(g['joint_ci']),f"{g['wins']}/{g['ties']}/{g['losses']}",'$'+fmt(b['pp'])+'$',interval(b['ci'])]))
save('srr_gaps',lines)
print('Verified all archived SRR controls, event counts, seeds and quotas.')
names=json.loads((root/('data/options' if portable else 'option_data')/'names.json').read_text())
lines=[]
for key,title in names.items():
    cells=[title]
    for panel in ['A','B1']:
        g=s[panel+'/models/'+key]
        a,b=[g['methods'][m]['accuracy'] for m in ['RFR','SRR']]
        cells.extend([f'{a:.3f}',f'{b:.3f}','$'+fmt(g['gaps']['RFR']['pp'])+'$','$'+f"{g['gaps']['RFR']['net_questions']:+d}".replace('+0','0')+'$'])
    lines.append(row(cells))
assert len(lines)==22
save('srr_models',lines)
