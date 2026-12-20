"""Diagnostic only; does not change policy ranks, calibration or H100 timings."""
from report import load,macro,auc,METHODS
from events import compare
from pathlib import Path
import numpy as np,sys,json
from report import R
def test(cells,groups,kind,label,fn):
    out=[]
    for c in cells:
        y=c['fix'] if kind=='direction' else c[kind]
        select=(c['fix']|c['harm']) if kind=='direction' else np.ones(96,dtype=bool)
        x=fn(c)
        out.append((dict(c,**{('net' if kind=='direction' else 'p'+kind):x}),auc(y[select],x[select])))
    own=[a for a,_ in out]
    if kind=='direction':
        ref=compare(own,groups,kind)
    else:
        ref=compare([dict(a,margin=c['pfix']+c['pharm']) for a,c in zip(own,cells)],groups,kind)
    return dict(mean=macro(out),contrast=ref['overall'],coverage=sum(v is not None for c,v in out))
def main():
    cells,g,models,_=load()
    result={}
    for k in ('fix','harm'):
        result[k]={label:test(cells,g,k,label,f) for label,f in {
            'dedicated':lambda c:c['p'+k],'common':lambda c:c['pfix']+c['pharm'],
            'margin':lambda c:c['margin'],'entropy':lambda c:np.array(c['forecasts']['entropy'])}.items()}
    options={m:lambda c,key=m:np.array(c['forecasts'][key]) for m in METHODS}
    options.update(conditional=lambda c:np.asarray(c['forecasts']['conditional']), prior=lambda c:.5*(1+np.asarray(c['forecasts']['forecast'])/np.maximum(np.asarray(c['forecasts']['instability']),1e-10)))
    result['direction']={m:test(cells,g,'direction',m,fn) for m,fn in options.items()}
    for c in cells:c['net']=np.asarray(c['forecasts']['conditional'])
    result['conditional_tests']={}
    for m in ['chance','margin','entropy','prior']:
        def reference(c):
            if m=='chance':return np.zeros(96)
            if m=='prior':return .5*(1+np.asarray(c['forecasts']['forecast'])/np.maximum(np.asarray(c['forecasts']['instability']),1e-10))
            return np.asarray(c['forecasts'][m])
        result['conditional_tests'][m]=compare([dict(c,margin=reference(c)) for c in cells],g,'direction')
        print(m,result['conditional_tests'][m]['overall'])
    result['conditional']=compare(cells,g,'direction')
    (R/'distinguish.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    for k in ('fix','harm','direction'):
        print(k,{m:round(v['mean'],4) for m,v in result[k].items()})
        print(result[k]['dedicated' if k!='direction' else 'entropy']['contrast'])
    lines=['# Что именно умеет прогноз по одному раннему состоянию','',
      'Вторичный анализ S49 на тех же ответах. Для исправления и порчи сравниваем отдельный прогноз с одним общим баллом, суммой двух рисков. Для направления сохраняем только реальные переходы между верным и ошибочным ответом. Оценка по полным рангам до продолжения. Попарные интервалы 95% по группам вопросов, без поправки на поиск, при фиксированных весах. Измеренное время политик см. в [основном отчёте](REPORT.md).','',
      '| Событие | Правило | AUROC | Δ к общей нестабильности или к margin для направления [95% ДИ] | Ячеек |','|---|---|---:|---:|---:|']
    for k in ('fix','harm','direction'):
        for m,v in result[k].items():
            d=v['contrast'];lo,hi=d['interval']
            lines.append(f"| {k} | {m} | {v['mean']:.4f} | {d['delta']:+.4f} [{lo:+.4f}, {hi:+.4f}] | {v['coverage']} |")
    lines+=['','## Охват на всех 22 наборах весов','',
      'Указаны приращения AUROC против неуверенности. Пропуски означают что ни в одной задаче не было одновременно обоих классов для расчёта показателя на этих весах. Рядом с числом указан охват задач из шести.','',
      '| Веса | Переходы к верному / к ошибочному | Исправление | Порча | Направление по разности | Направление по условной доле |','|---|---:|---:|---:|---:|---:|']
    e=json.loads((R/'events.json').read_text())
    e['direction']=compare([dict(c,net=c['pfix']-c['pharm']) for c in cells],g,'direction')
    e['conditional']=result['conditional']
    for t in sorted(models):
        def item(k):
            a=e[k]['models'].get(t)
            return f"{a['delta']:+.3f} ({a['n']})" if a else '—'
        xx=[sum(c[k].sum() for c in cells if c['tag']==t) for k in ('fix','harm')]
        lines.append(f'| {t} | {xx[0]} / {xx[1]} | '+' | '.join(item(k) for k in ('fix','harm','direction','conditional'))+' |')
    (R/'DIRECTION_RU.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
