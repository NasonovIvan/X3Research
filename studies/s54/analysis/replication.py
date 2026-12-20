"""Reevaluate the original S50 method on identical common-time curves and sign labels."""
from report import R,load,merge,base,ev,METHODS,macro,auc,np,json
from events import compare
def main():
    cells,g,models,meta=load()
    result=base.read(R/'results.json')
    main=base.read(R/'events.json')
    boot=base.Bootstrap(g)
    merged,gr=merge(cells,g)
    d={}
    lines=['# S54. Сравнение нового предиктора с прежним на одинаковых вопросах','',
      'S50 обучается на тех же 1 728 примерах и измеряется в том же прогоне, что и новый алгоритм. Первые две строки таблицы относятся к двум непересекающимся парам задач. AUROC измеряет направление среди фактических изменений правильности. Точность измеряется по всем вопросам при общем времени H100 на втором повторе. Разности точности указаны в п.п.','',
      '| Задачи | Исправления / порча | AUROC новый / S50 / без изменения состояний | Точность новый / S50 / уверенность, % | Δ новый к уверенности | Δ S50 к уверенности | Δ новый к S50 |','|---|---:|---|---|---:|---:|---:|']
    for label,title,subset in [('external','Social IQa и WinoGrande',['social','wino']),('repeat','MMLU и HellaSwag',['mmlu','hellaswag']),('pooled','Все четыре',list(gr)),*((t,t,[t]) for t in sorted(gr))]:
        sample=[r for r in merged if r['task'] in subset]
        rows=[];ev.CHOICES={k:None for k in g if k[:-2] in subset}
        for c in cells:
            if c['task'][:-2] not in subset:continue
            curves=c['runs'][1];cap=curves['margin'].times[4]
            left=max(x.times[0] for x in curves.values());right=min(x.times[-1] for x in curves.values())
            if left>right:continue
            cap=np.clip(cap,left,right)
            rows.append((c,curves,{m:x.at(cap) for m,x in curves.items()}))
        methods=['transfer','content','static','margin','instability']
        subset_g={k:v for k,v in gr.items() if k in subset}
        summary={};quad={}
        for m in methods:
            x=[]
            for c in sample:
                f=c['forecasts'];key=dict(content='sign',transfer='new_sign',static='static_sign',margin='margin',instability='instability')[m]
                x.append(dict(c,net=np.asarray(f[key]),margin=np.zeros_like(c['net'])))
            v=compare(x,subset_g,'direction',.05)
            summary[m]=dict(auc=.5+v['overall']['delta'],models=len(v['models']),interval=[.5+a for a in v['overall']['interval']])
        for a,b in [('transfer','margin'),('transfer','content'),('content','margin'),('content','instability'),('transfer','static'),('transfer','instability'),('transfer','placebo54')]:
            obj=ev.contrast(rows,a,b,boot,1-.05/9,set(METHODS),False)['full']
            z=obj['values']
            quad[a+'-'+b]=dict(cells=obj['cells'],a=100*z['accuracy_a']['value'],b=100*z['accuracy_b']['value'],delta=100*z['net']['value'],ci=[100*t for t in z['net']['ci']])
        if label in main:
            assert abs(summary['transfer']['auc']-main[label]['transfer']['auc'])<1e-8
            assert abs(summary['content']['auc']-main[label]['s50']['auc'])<1e-8
            full=result['common' if label=='pooled' else label]['results']['margin']['pair']['full']
            assert abs(quad['transfer-margin']['delta']-100*full['values']['net']['value'])<1e-7
        fix,harm=[int(sum(r[k].sum() for r in sample)) for k in ('fix','harm')]
        d[label]=dict(sign=summary,accuracy=quad,fix=fix,harm=harm)
        auc_col=' / '.join(f"{summary[k]['auc']:.3f}" for k in ('transfer','content','static'))
        values=' / '.join(f'{v:.3f}' for v in (quad['transfer-margin']['a'],quad['content-margin']['a'],quad['transfer-margin']['b']))
        delta=' | '.join(f"{quad[k]['delta']:+.3f}" for k in ('transfer-margin','content-margin','transfer-content'))
        lines.append(f'| {title} | {fix} / {harm} | {auc_col} | {values} | {delta} |')
    lines+=['','## Интервалы разностей при общей достижимой длительности','','| Группа | Сравнение | Δ п.п. [99,44%] | Ячеек |','|---|---|---:|---:|']
    for label in ('external','repeat','pooled'):
        for method,s in d[label]['accuracy'].items():
            lines.append(f"| {label} | {method} | {s['delta']:+.3f} [{s['ci'][0]:+.3f}, {s['ci'][1]:+.3f}] | {s['cells']} |")
    lines+=['','transfer — новая версия, content — S50, static — новая калибровка без изменения представлений, margin — правило уверенности, instability — вероятность изменения правильности, placebo54 — варианты другого вопроса. Для общей точности новой версии интервалы учитывают девять сравнений. Остальные проверки описательные. Интервалы условны на фиксированных моделях и таймингах.']
    (R/'REPLICATION_RU.md').write_text('\n'.join(lines)+'\n')
    (R/'replication.json').write_text(json.dumps(d,indent=2,allow_nan=False))
if __name__=='__main__':main()
