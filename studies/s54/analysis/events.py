"""Paired discrimination conditional on a correctness transition with fixed cell support."""
from report import load,base,macro,R,merge,auc
import json,numpy as np
from collections import defaultdict
def pairs(cell,kind):
    if kind=='direction':
        positive=cell['fix'];negative=cell['harm'];score=cell['net']
    else:
        positive=cell[kind];negative=~positive;score=cell['p'+kind]
    if not positive.any() or not negative.any():return
    def wins(s):
        delta=s[positive,None]-s[negative][None,:]
        return (delta>0)+.5*(delta==0)
    return positive,negative,wins(score),wins(cell['margin'])
def compare(cells,groups,kind,alpha=.05):
    # Positive random weights avoid removing an entire rare class from a cell.
    # Common weights across all models and both questions in each graph world.
    rng=np.random.default_rng(4513);w={}
    for gid in sorted({i for g in groups.values() for i in g}):w[gid]=rng.exponential(size=3000)
    weights={k:np.stack([w[g] for g in v],1) for k,v in groups.items()}
    models=defaultdict(list);tasks=defaultdict(list);pool=defaultdict(lambda:defaultdict(list))
    for c in cells:
        r=pairs(c,kind)
        if r is None:continue
        pos,neg,new,old=r;d=new-old
        u=weights[c['task']][:,pos];v=weights[c['task']][:,neg]
        reps=((u@d)*v).sum(1)/(u.sum(1)*v.sum(1))
        value=np.r_[d.mean(),reps]
        pool[c['task']][c['family']].append(value)
        models[c['tag']].append(value)
        tasks[c['task']].append((c,float(d.mean())))
    def item(x):
        return dict(delta=x[0],interval=np.quantile(x[1:],[alpha/2,1-alpha/2]).tolist())
    by_task={t:np.mean([np.mean(v,0) for v in table.values()],0) for t,table in pool.items()}
    return dict(overall=item(np.mean(list(by_task.values()),0)),tasks={k:item(x) for k,x in by_task.items()},
                models={k:dict(**item(np.mean(v,0)),n=len(v)) for k,v in models.items()})
def audit(cells,g,mn=1,full=False):
    selected=[]
    for c in cells:
        if min(c['fix'].sum(),c['harm'].sum())<mn:continue
        f=c['forecasts']
        s47=.5*(1+np.asarray(f['forecast'])/np.maximum(np.asarray(f['instability']),1e-10))
        scores=dict(chance=np.zeros_like(c['net']),s47=s47,margin=c['margin'],entropy=np.asarray(f['entropy']),
             instability=np.asarray(f['instability']),s50=np.asarray(f['sign']),static=np.asarray(f['static_sign']),placebo=np.asarray(f['broken_sign']),s49=np.asarray(f['conditional']),probe=np.asarray(f['probe']),transfer=c['net'])
        selected.append(dict(c,scores=scores))
    out={}
    for m in selected[0]['scores']:
        primary=full and m in ('chance','s50','static')
        data=[dict(c,margin=c['scores'][m]) for c in selected]
        stat=compare(data,g,'direction',.05/3 if primary else .05)
        counts=[(c['fix'].sum()*c['harm'].sum(),pairs(c,'direction')[3].mean()) for c in data]
        stat.update(auc=macro([(c,v) for c,(_,v) in zip(data,counts)]),pair_weighted=float(sum(n*v for n,v in counts)/sum(n for n,v in counts)),pairs=int(sum(n for n,_ in counts)),ncells=len(data))
        out[m]=stat
    return out
def main():
    cells,g,_,_=load()
    allcells,groups=merge(cells,g)
    d=dict(pooled=audit(allcells,groups,1,True),dense=audit(allcells,groups,5))
    for label,subset in [('external',('social','wino')),('repeat',('mmlu','hellaswag'))]:
        xx=[r for r in allcells if r['task'] in subset]
        gg={k:v for k,v in groups.items() if k in subset}
        d[label]=audit(xx,gg,1,True)
        d[label+'_dense']=audit(xx,gg,5)
    for k in ('fix','harm'):
        d[k]=compare(allcells,groups,k)
    (R/'events.json').write_text(json.dumps(d,indent=2,allow_nan=False))
    lines=['# S54. Что можно узнать до следующего цикла?','',
      'Учитываем только пары исправлений и порчи внутри одной модели и одной задачи. Основная оценка объединяет четыре панели до подсчёта AUROC. В столбце с весами пар каждая пара равноправна. В основном столбце равноправны задачи и группы моделей. В скобках интервалы парной разности transfer минус соответствующий балл. Для случайного порядка, S50 и static на основных срезах указаны 98,33% интервалы, остальные 95% описательные. Веса вопросов общие для всех моделей. Состав ячеек фиксирован.','']
    for k,title in [('external','Social IQa и WinoGrande, основная проверка'),('repeat','MMLU и HellaSwag, повторение'),('pooled','Все четыре задачи'),('external_dense','Новые задачи, ≥5 событий каждого знака'),('repeat_dense','Повторение, ≥5 событий каждого знака'),('dense','Все задачи, ≥5 событий каждого знака')]:
        v=d[k];u=v['transfer']
        lines.extend([f"## {title}",'',f"Чекпойнтов {len(u['models'])}, ячеек {u['ncells']}, пар {u['pairs']}.",'',
            '| Балл | AUROC | С весами пар | Δ transfer [ДИ] | Выше / ниже / поровну по весам |','|---|---:|---:|---:|---:|'])
        for m,r in v.items():
            a=r['overall'];lo,hi=a['interval'];q=np.array([i['delta'] for i in r['models'].values()])
            lines.append(f"| {m} | {r['auc']:.4f} | {r['pair_weighted']:.4f} | {a['delta']:+.4f} [{lo:+.4f}, {hi:+.4f}] | {(q>1e-9).sum()} / {(q< -1e-9).sum()} / {(abs(q)<=1e-9).sum()} |")
        lines+=['']
    lines+=['## По чекпойнтам','','AUROC рассчитывается только в задачах с исправлениями и порчей одновременно. В столбцах событий суммарные числа по всем задачам. Прочерк означает отсутствие сравнимых пар.','',
            '| Веса | Исправления / порча | Задач | transfer | S50 | Неуверенность | Нестабильность |','|---|---:|---:|---:|---:|---:|---:|']
    for tag in sorted({c['tag'] for c in allcells}):
        f,h=[sum(c[k].sum() for c in allcells if c['tag']==tag) for k in ('fix','harm')]
        r=d['pooled']['chance']['models'].get(tag)
        a=['—']*4 if not r else [f"{.5+r['delta']-d['pooled'][m]['models'][tag]['delta']:.3f}" for m in ['transfer','s50','margin','instability']]
        lines.append(f"| {tag} | {f} / {h} | {r['n'] if r else 0} | "+' | '.join(a)+' |')
    (R/'DIRECTION_RU.md').write_text('\n'.join(lines)+'\n')
    print(d['pooled']['chance']['overall'],d['pooled']['s47']['overall'])
if __name__=='__main__':main()
