"""Recompute paired results and render the option ablation tables."""
from pathlib import Path
from analyze import analyze
import csv,json
p=Path(__file__).resolve().parent
out=p.parent.parent/'tables' if p.parent.name=='data' else p.parent/'tables'
j=analyze(p)
def signed(x):return f'{x:+.3f}' if abs(x)>=.0005 else '0.000'
def interval(v):return '$['+','.join(map(signed,v))+']$'
def row(*items):return ' & '.join(items)+r'\\'
def write(name,rows):(out/(name+'.tex')).write_text('\n'.join(rows+[r'\bottomrule'])+'\n')
def gap(x):return '$'+signed(x)+'$'
def bold(x):return r'\textbf{'+f'{x:.3f}'+'}'
rows=[]
for panel,name in [('A','Four tasks'),('B1','Cosmos QA')]:
 if rows:rows.append(r'\midrule')
 for mode,budget in [('k32','32'),('time','Time')]:
  a=j[mode][panel]['all'];r,c,m=a['methods'].values()
  rows.append(row(name if mode=='k32' else '',budget,bold(r['accuracy']),f"{c['accuracy']:.3f}",f"{m['accuracy']:.3f}",gap(a['pp']),interval(a['questions']['ci95']),interval(a['groups_questions']['ci95']),'/'.join(str(a[k]) for k in ('wins','losses','ties'))))
write('option_summary',rows)
records=list(csv.DictReader((p/'tasks.csv').open()))
rows=[]
for name,display in [('hellaswag','HellaSwag'),('social','Social IQa'),('wino','WinoGrande'),('mmlu','MMLU'),('cosmos','Cosmos QA')]:
 if name=='cosmos':rows.append(r'\midrule')
 line=[display]
 for mode in ['k32','time']:
  r,c,m=[x for x in records if x['name']==name and x['mode']==mode]
  line.extend([gap(float(r['pp'])),interval(json.loads(r['paired_ci95'])),gap(float(r['repairs'])-float(c['repairs'])),gap(float(r['damage'])-float(c['damage']))])
 rows.append(row(*line))
write('option_tasks',rows)
names=json.loads((p/'names.json').read_text())
records={(r['name'],r['mode'],r['method']):r for r in csv.DictReader((p/'models.csv').open())}
rows=[]
for x,name in names.items():
 line=[name]
 for panel in ['A','B1']:
  record=lambda mode,method:records[panel+'/'+x,mode,method]
  for method in ('RFR','no_option'):
   line.append('%.3f'%float(record('k32',method)['accuracy']))
  for mode in ('k32','time'):line.append(gap(float(record(mode,'RFR')['pp'])))
 rows.append(row(*line))
assert len(rows)==22
write('option_models',rows)
