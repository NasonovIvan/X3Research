"""Recompute all policy outcomes from the raw archive of real one-step decisions."""
from pathlib import Path
import numpy as np
import sys,json,zipfile,io,gzip,hashlib
from collections import defaultdict
S=Path(__file__).resolve().parents[1]
H=S.parent
R=Path(sys.argv[1]).resolve().parent/S.name
sys.path.insert(0,str(H.parent/'development'))
import evaluate as ev
base=ev.base
METHODS=['margin','entropy','forecast','instability','paired','content','text_only','static','placebo54','transfer']
def load():
    labs=base.read(S/'labels.json');fams=base.read(S/'families.json')
    raw=(R/'raw.zip').read_bytes()
    cells=[];groups={};models={}
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        assert not z.testzip()
        meta=json.loads(z.read('meta.json'))
        assert not meta['failures'] and meta['seal']==base.read(R/'meta.json')['seal']
        for tag,f in sorted(fams.items()):
            v=json.loads(gzip.decompress(z.read(tag+'_trajectory')))
            assert v['seal']==meta['seal']
            r=v['data']['value'];assert r['calibration_count']==1728;d,l=r['depths']
            assert l==d+1 and set(r['tasks'])==set(labs)
            models[tag]=dict(family=f,depth=d,fit_ms=r['fit_ms'])
            for t,p in r['tasks'].items():
                ids=p['ids'];assert len(ids)==len(set(ids))==96 and set(ids)==set(labs[t])
                g=[labs[t][i]['group'] for i in ids];assert groups.setdefault(t,g)==g
                y=np.array([labs[t][i]['gold'] for i in ids])
                e=np.array(p['early']);late=np.array(p['late'])
                fix=(e!=y)&(late==y);harm=(e==y)&(late!=y)
                curves=[];mismatches=0
                for rep in p['runs']:
                    assert set(rep)==set(METHODS)
                    for m,q in rep.items():
                        assert np.array_equal(e,q['early'])
                        mismatches+=np.sum(late[q['order']]!=q['late'])
                    curves.append({m:base.make_curve(q,lambda i,v:y[i]==v,False) for m,q in rep.items()})
                a,b,sw=np.array(p['audit']).T
                assert np.isfinite(a+b+sw).all()
                cells.append(dict(task=t,tag=tag,family=f,ids=ids,runs=curves,
                    direct=np.array(p['direct'])==y,combined=np.array(p['combined'])==y,correct=e==y,fix=fix,harm=harm,changed=fix|harm,pfix=a,pharm=b,
                    forecasts=p["forecasts"],ranks={m: q['order'] for m,q in p['runs'][-1].items()},switch=sw,net=np.asarray(p['forecasts']['new_sign']),margin=np.array(p['confidence']),mismatch=int(mismatches),cache_error=p['cache_error']))
    assert len(cells)==352 and len(groups)==16
    assert len({k for ids in groups.values() for k in ids})==1536
    ev.CHOICES={k:None for k in groups}
    return cells,groups,models,meta
def timing(cells,rep,mode,boot):
    rows=[];cost=[]
    for c in cells:
        curves=c['runs'][rep];cap=curves['margin'].times[4]
        if mode=='common':
            left=max(x.times[0] for x in curves.values());right=min(x.times[-1] for x in curves.values())
            if left>right:continue
            cap=np.clip(cap,left,right)
        opts={m:x.fixed() if mode=='fixed' else x.at(cap) for m,x in curves.items()}
        rows.append((c,curves,opts))
        cost.append({m:dict(start=float(x.times[0]),end32=float(x.times[4]),cap=float(cap),n=opts[m].n) for m,x in curves.items()})
    contrasts={}
    for m in METHODS[:-1]:
        pairs=ev.contrast(rows,'transfer',m,boot,1-.05/9,{'transfer',m})
        common=ev.contrast(rows,'transfer',m,boot,1-.05/9,set(METHODS),False)
        contrasts[m]=dict(pair=pairs,shared=common['full'])
    return dict(results=contrasts,cost=cost)
def auc(y,score):
    delta=score[y,None]-score[~y][None,:]
    if not delta.size:return None
    return float((delta>0).mean()+.5*(delta==0).mean())
def macro(arr):
    d=defaultdict(lambda:defaultdict(list))
    for c,v in arr:
        if v is not None:d[c['task']][c['family']].append(v)
    return float(np.mean([np.mean([np.mean(a) for a in f.values()]) for f in d.values()])) if d else None
def risk(cells):
    out={}
    for kind in ('fix','harm','direction','changed'):
        records=[]
        for c in cells:
            use=c['fix']|c['harm'] if kind=='direction' else np.ones(len(c['fix']),dtype=bool)
            y=c['fix' if kind=='direction' else kind][use]
            x=c[dict(fix='pfix',harm='pharm',direction='net',changed='switch')[kind]][use]
            ref=c['margin'][use]
            if kind=='direction':
                # Large early uncertainty predicts a repair rather than a spoil.
                assert np.all(y!=c['harm'][use])
            if y.any() and (~y).any():
                records.append((c,auc(y,x),auc(y,ref)))
        out[kind]=dict(n=len(records),new=macro([(c,x) for c,x,_ in records]),margin=macro([(c,x) for c,_,x in records]))
    return out
def render(data):
    lines=['# №3. Когда следующий цикл исправляет ответ?','',
      'Сравниваем решения до дополнительного цикла. Все правила используют один и тот же ранний ответ и при продолжении принимают один и тот же поздний argmax. Время включает выбор, индексацию сохранённых состояний и один цикл на H100. Разовая калибровка учитывается отдельно.','',
      f"Прогон на {data['device']}. 22 набора весов, 7 групп происхождения, 4 задачи по 384 вопроса. Всего 33 792 решений. До отбора вопросов доступно {data['fix']} исправлений и {data['harm']} переходов от правильного ответа к ошибке. Расхождений позднего ответа при смене батча {data['mismatches']} из {352*10*2*64}. Максимальная разница логитов для полного и продолженного вычисления на проверочных батчах {data['max_error']:.5g}.",'',
      '## Определение события до продолжения','',
      'AUROC внутри одной модели и задачи, затем среднее по группам происхождения и задачам. Включены ячейки с обоими классами. Для строки «исправление или порча» оставлены только фактические изменения правильности.','',
      '| Событие | Прогноз | Неуверенность | Ячеек из 88 |','|---|---:|---:|---:|']
    for k,title in [('fix','Исправление'),('harm','Порча'),('changed','Смена правильности'),('direction','Исправление или порча')]:
        v=data['risk'][k];lines.append(f"| {title} | {v['new']:.3f} | {v['margin']:.3f} | {v['n']} |")
    for mode,title in [('warm','Бюджет уверенности, второй повтор'),('common','Ближайшее общее достижимое время'),('fixed','Ровно 32 продолжения'),('cold','Бюджет уверенности, первый повтор')]:
        lines+=['','## '+title,'','| Соперник | Наш / его результат, % | Δ п.п. [99,44% ДИ] | Исправления / порчи у нас, % | У соперника, % | Вопросов продолжено у нас / у него | Модели +/−/= с 16 панелями задач | Ячеек |','|---|---:|---:|---:|---:|---:|---:|---:|']
        for m,obj in data[mode]['results'].items():
            pair=obj['pair'];full=pair['full']
            if full is None:continue
            x=full['values'];b=pair['breadth']['tag']
            def get(k):return 100*x[k]['value']
            lo,hi=np.array(x['net']['ci'])*100
            lines.append(f"| {m} | {get('accuracy_a'):.3f} / {get('accuracy_b'):.3f} | {get('net'):+.3f} [{lo:+.3f}, {hi:+.3f}] | {get('raw_fix_a'):.2f} / {get('raw_spoil_a'):.2f} | {get('raw_fix_b'):.2f} / {get('raw_spoil_b'):.2f} | {get('selected_a')/100:.1f} / {get('selected_b')/100:.1f} | {b['positive']}/{b['negative']}/{b['ties']} | {full['cells']} |")
    lines+=['','## Все модели и задачи при одинаковом времени','',
        'Разница точности к каждому сопернику, п.п. Общий бюджет в каждой ячейке приведён к пересечению десяти измеренных кривых. Если ячейка не покрыта, она исключена и её отсутствие видно в столбце охвата.','',
        '| Модель или задача | Циклы | Ячеек | '+' | '.join(METHODS[:-1])+' |','|---|---|---:|'+'---:|'*9]
    for scope in ('tag','task'):
        for key in sorted(data['common']['results']['margin']['pair']['scopes'][scope]):
            parts=[data['common']['results'][m]['pair']['scopes'][scope][key] for m in METHODS[:-1]]
            if parts[0] is None:continue
            d=data['models'][key]['depth'] if scope=='tag' else None
            lines.append('| '+key+' | '+(f'{d}→{d+1}' if d else 'все')+' | '+str(parts[0]['cells'])+' | '+' | '.join(f"{100*j['values']['net']['value']:+.2f}" for j in parts)+' |')
    lines+=['',f"Медиана разового сбора 1 728 калибровочных исходов и подгонки на модель {np.median([v['fit_ms'] for v in data['models'].values()])/1000:.2f} с. Интервалы построены по общим группам вопросов, при фиксированных временах и моделях. Для отдельных моделей указано направление точечных разностей. Только контроль paired дополнительно использует переходы S47. Направление оценивается по условной вероятности.",'','[Протокол](../PLAN.md) · [Численные результаты](results.json)']
    (R/'REPORT.md').write_text('\n'.join(lines)+'\n')
def merge(cells,groups):
    by=defaultdict(list)
    for c in cells:by[c['tag'],c['task'][:-2]].append(c)
    new=[];g={}
    for (tag,t),pair in sorted(by.items()):
        rows=sorted(pair,key=lambda c:c['task'])
        assert len(rows)==4
        g[t]=sum([groups[c['task']] for c in rows],[])
        q=dict(tag=tag,family=rows[0]['family'],task=t)
        for k in ['fix','harm','changed','pfix','pharm','switch','net','margin']:
            q[k]=np.concatenate([r[k] for r in rows])
        q['forecasts']={k:np.concatenate([r['forecasts'][k] for r in rows]) for k in rows[0]['forecasts']}
        new.append(q)
    return new,g
def main():
    cells,groups,models,meta=load()
    result=dict(models=models,device=meta['device'],seal=meta['seal'],risk=risk(merge(cells,groups)[0]),max_error=max(c['cache_error'] for c in cells),mismatches=sum(c['mismatch'] for c in cells))
    for k in ('fix','harm'):result[k]=int(sum(c[k].sum() for c in cells))
    boot=base.Bootstrap(groups)
    for name,rep,mode in [('warm',1,'time'),('cold',0,'time'),('common',1,'common'),('fixed',1,'fixed')]:
        result[name]=timing(cells,rep,mode,boot)
    for label,subset in [('external',('social','wino')),('repeat',('mmlu','hellaswag'))]:
        cut=[r for r in cells if r['task'][:-2] in subset]
        ev.CHOICES={k:None for k in groups if k[:-2] in subset}
        result[label]=timing(cut,1,'common',boot)
    (R/'results.json').write_text(json.dumps(result,allow_nan=False))
    render(result)
if __name__=='__main__':main()
