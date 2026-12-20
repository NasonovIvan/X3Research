"""Exploratory robustness. Never train or select using these test labels."""
from report import load,merge,macro,auc,R,S
import numpy as np,json
def main():
 c,g,models,meta=load()
 q,_=merge(c,g)
 results=json.loads((R/'results.json').read_text())
 all_results=results['common']['results']
 groups=sorted(set(x['family'] for x in c))
 tasks=sorted(set(x['task'] for x in q))
 total=all_results['margin']['pair']['full']['cells']
 def subset(t=None,omit=None,matched=None):
    rows=[x for x in q if x['family']!=omit and (not t or t==x['task'])]
    z=[]
    for x in rows:
        a=x['fix'];b=x['harm']
        if not (a.any() and b.any()):continue
        conf=x['margin'];near=np.abs(conf[a,None]-conf[None,b])<=(1. if matched is None else matched)
        if not near.any():continue
        def disc(v):
            d=(v[a,None]-v[None,b])[near]
            return float((d>0).mean()+.5*(d==0).mean())
        z.append((x,disc(x['net']),disc(conf),int(near.sum())))
    if not z:return {}
    res=dict(ncells=len(z),models=len({x[0]['tag'] for x in z}),pairs=sum(u[3] for u in z),auc=macro([(x,a) for x,a,_,_ in z]),ref=macro([(x,b) for x,_,b,_ in z]))
    if matched is None:
        for m in ['margin','instability','text_only','paired']:
            stats=all_results[m]['pair']['scopes']
            if t:
                w=[v for k,v in stats['task'].items() if k[:-2]==t and v]
            else:
                w=[v for k,v in stats['family'].items() if k!=omit and v]
            if total==len(c) or t:res[m]=float(100*np.mean([v['values']['net']['value'] for v in w]))
    return res
 def score(k):
    return 100*macro([(x,x[k].mean()) for x in c])
 a=dict(full=subset(),matched={str(t):subset(matched=t) for t in [.005,.01,.02,.05]},
        leave_group_out={f:subset(omit=f) for f in groups},tasks={t:subset(t) for t in tasks},
        early=score('correct'),always=score('correct')+score('fix')-score('harm'),oracle=score('correct')+score('fix'),covered=total,possible=len(c))
 if 'direct' in c[0]:a.update(direct=score('direct'),combined=score('combined'))
 assert abs(a['full']['auc']-results['risk']['direction']['new'])<1e-10
 if total==len(c):assert abs(a['full']['margin']-100*all_results['margin']['pair']['full']['values']['net']['value'])<1e-10
 (R/'sensitivity.json').write_text(json.dumps(a,indent=2,allow_nan=False))
 lines=['# Проверки устойчивости '+S.name,'',
 'Дополнительные описательные срезы. На всех вопросах взвешенная точность раннего ответа %.2f%%, продолжения на каждом вопросе %.2f%%. При знании правильного ответа можно было бы достичь %.2f%%, выбирая из этих двух ответов.'%(a['early'],a['always'],a['oracle']),'',
 f"Общий бюджет доступен в {total} из {len(c)} ячеек «веса × панель задачи». При неполном охвате разбивку бюджета с исключением групп опускаем. Исключения групп сделаны при подсчёте метрик. Это проверка чувствительности среднего. Предиктор по-прежнему калибруется на других вопросах данного чекпойнта.",'',
 '| Выборка | Веса с парами | Пар | AUROC | По уверенности | Δ точности к margin, п.п. | К instability |','|---|---:|---:|---:|---:|---:|---:|']
 def row(k,v):
    if not v:return
    stats=[f"{v[i]:+.3f}" if i in v else '—' for i in ('margin','instability')]
    lines.append(f"| {k} | {v['models']} | {v['pairs']} | {v['auc']:.4f} | {v['ref']:.4f} | "+' | '.join(stats)+' |')
 row('Все',a['full'])
 for k,v in a['tasks'].items():row(k,v)
 for k,v in a['leave_group_out'].items():row('Без '+k,v)
 for k,v in a['matched'].items():row('Различие разрывов ≤ '+k,v)
 lines+=['','Каждая пара содержит одно исправление и одну порчу в одной задаче и на одном чекпойнте. В последних четырёх строках ограничена абсолютная разность двух разрывов вероятностей между лидером и вторым вариантом. При разных порогах меняется и состав ячеек. Пары зависимы, поэтому их число не является размером независимой выборки.']
 if 'direct' in a:lines+=['',f"Дополнительная диагностика без замера времени и без второго цикла. Прямой argmax по линейной оценке вариантов {a['direct']:.2f}%, по её сумме с ранними логитами {a['combined']:.2f}%. В этой проверке разрешена замена ответа другим способом, поэтому её нельзя включать в основное сравнение стратегий продолжения."]
 (R/'SENSITIVITY_RU.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
