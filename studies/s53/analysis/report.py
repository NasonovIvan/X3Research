"""Average over controls before aggregating paired AUROC differences, keeping d+1 fixed."""
from pathlib import Path
from collections import defaultdict
import io,base64,gzip,zipfile,json
import numpy as np
import sys
S=Path(__file__).resolve().parents[1]
R=Path(sys.argv[1]).resolve()
def read(p):return json.loads(p.read_bytes())
def dataset(n):
    s=R.parent/f's{n}'
    raw=(s/'raw.zip').read_bytes()
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        assert not z.testzip()
        seal=read(s/'meta.json')['seal']
        assert seal==json.loads(z.read('meta.json'))['seal']
        out={}
        for tag in read(S/'families.json'):
            x=json.loads(gzip.decompress(z.read(tag+'_trajectory')))
            assert x['seal']==seal
            out[tag]=x['data']['value']['tasks']
        return out
def aggregate(rows):
    by=defaultdict(lambda:defaultdict(list))
    for (task,family,tag),v in rows:
        by[task][family].append(v)
    macro={k:np.mean([np.mean(x,axis=0) for x in d.values()],axis=0) for k,d in by.items()}
    return np.mean(list(macro.values()),axis=0),macro
def evaluate(n,shadow,strict=False):
    orig=dataset(n)
    labs=read(S.parent/f's{n}/labels.json')
    rng=np.random.default_rng(539140+n)
    boot={g:rng.exponential(size=3000) for g in sorted({v['group'] for rows in labs.values() for v in rows.values()})}
    cells=defaultdict(list);krows=[];errors=[];err_sign=[];orig_sign=[];direct_mismatch=0;late_count=0
    drift={};skipped=[]
    for tag,fam in read(S/'families.json').items():
        diff=0;bad=0;ndiff=0
        for task,p in orig[tag].items():
            v=shadow[tag][task]
            assert p['ids']==v['ids']
            bad+=int(np.sum(np.array(p['early'])!=v['early']))
            x=np.frombuffer(base64.b64decode(v['scores']),dtype='<f4').reshape(32,96)
            diff=max(diff,float(abs(x[0]-p['forecasts']['sign']).max()),float(abs(np.array(v['intensity'])-p['forecasts']['instability']).max()))
            ndiff+=int(np.sum(x[0]!=p['forecasts']['sign']))
        if bad or diff:
            drift[tag]=dict(early=bad,sign=ndiff,max_abs=diff)
            if strict:
                skipped.append(tag)
                continue
        for task,p in orig[tag].items():
            v=shadow[tag][task]
            match=np.array(p['early'])==v['early']
            ix=(task[:-2],fam,tag)
            y=np.array([labs[task][i]['gold'] for i in p['ids']])
            groups=[labs[task][i]['group'] for i in p['ids']]
            e=y==p['early'];l=y==p['late'];late_count+=len(e)
            scores=np.frombuffer(base64.b64decode(v['scores']),dtype='<f4').reshape(32,96)
            assert np.isfinite(scores).all()
            errors.append(abs(scores[0]-p['forecasts']['sign']).max())
            err_sign.append(abs(np.array(v['intensity'])-p['forecasts']['instability']).max())
            if n==52:
                orig_sign.append(abs(scores[1]-p['forecasts']['shuffle_sign']).max())
                direct_mismatch+=int(np.sum(np.array(p['combined'])!=v['combined']))
            cells[ix].append((scores,~e&l&match,e&~l&match,groups))
            if not match.all():continue
            priority=(2*scores-1)*np.asarray(v['intensity'])
            choose=np.argsort(-priority,axis=1,kind='stable')[:,:32]
            acc=e.mean()+(l.astype(float)-e)[choose].sum(1)/96
            krows.append((ix,np.r_[e.mean(),l.mean(),(y==v['direct']).mean(),(y==v['combined']).mean(),acc]))
    auc=[];dense=[];w=[];reps=[]
    for ix,panels in cells.items():
        assert len(panels)==2
        scores,fix,harm,group=[np.concatenate(col,axis=-1) for col in zip(*panels)]
        if not (fix.any() and harm.any()):continue
        d=scores[:,fix,None]-scores[:,None,harm]
        wins=(d>0)+.5*(d==0)
        av=wins.mean((1,2))
        auc.append((ix,av));w.append(int(fix.sum()*harm.sum()))
        if min(fix.sum(),harm.sum())>=5:dense.append((ix,av))
        contrast=wins[0]-wins[1:].mean(0)
        u=np.stack([boot[x] for x in group[fix]],1)
        v=np.stack([boot[x] for x in group[harm]],1)
        reps.append((ix,((u@contrast)*v).sum(1)/(u.sum(1)*v.sum(1))))
    a,t=aggregate(auc);b,_=aggregate(dense);c=np.average([x for k,x in auc],weights=w,axis=0)
    interval=np.quantile(aggregate(reps)[0],[.0125,.9875])
    acc,bytask=aggregate(krows)
    def brief(x):
        return dict(real=x[0],mean=x[1:].mean(),minimum=x[1:].min(),maximum=x[1:].max(),first=x[1],delta=x[0]-x[1:].mean(),above=int(sum(x[1:]>x[0])))
    def choice(x):
        return dict(early=x[0],late=x[1],direct=x[2],combined=x[3],quota=brief(x[4:]))
    return dict(n=late_count,drift=drift,excluded=skipped,corrected=sum(v["early"] for v in drift.values()),quota_rows=len(krows)*96,max_diff=max(errors),max_intensity_diff=max(err_sign),first_diff=max(orig_sign,default=None),direct_mismatch=direct_mismatch,
        pooled=brief(a),ci=interval.tolist(),dense=brief(b),pairs=brief(c),quota=choice(acc),tasks={k:dict(**brief(x),**choice(bytask[k])) for k,x in t.items()},shifts=a.tolist())
def render(res):
    lines=['# №3. Насколько важна связь между вопросом и представлениями вариантов?','',
      'Сравниваем неизменённую процедуру S50 с 31 циклической перестановкой представлений между вопросами. Условное направление среди фактических изменений правильности. Контрольная оценка — среднее AUROC, рассчитанных по отдельности. Для каждого сдвига сохраняются позиции вариантов, представление вопроса и прогноз перехода. Состояния вариантов относятся к другому вопросу. Перестановки общие для всех весов. Это повторный анализ тех же вопросов.','']
    for n,r in res.items():
        v=r['pooled'];ci=r['ci']
        lines+=['## S'+str(n),'',f"Решений {r['n']}. Порядок совпал. Ранний ответ изменился в {r['corrected']} случаях. Эти строки исключены из проверки направления, из анализа квоты исключены целые пакеты с различиями, осталось {r['quota_rows']} строк. Наибольшее абсолютное отклонение балла направления от исходного запуска {r['max_diff']:.5g}, интенсивности {r['max_intensity_diff']:.5g}.",
        '',f"AUROC {v['real']:.4f} против {v['mean']:.4f}, Δ {v['delta']:+.4f} [97,5% ДИ {ci[0]:+.4f}, {ci[1]:+.4f}]. Контроли от {v['minimum']:.4f} до {v['maximum']:.4f}, выше исходного {v['above']}/31. Доля перестановок не используется как p-значение.",
        '',f"При ≥5 событиях каждого знака {r['dense']['real']:.4f} против {r['dense']['mean']:.4f}. По всем парам с равным весом {r['pairs']['real']:.4f} против {r['pairs']['mean']:.4f}.",'',
        '| Задача | AUROC | При сдвиге | Δ | Точность 32/96, % | При сдвиге, % | Рано, % | Линейное чтение, % | Сумма, % | Поздно, % |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for k,x in [('Все',dict(**v,**r['quota'])),*sorted(r['tasks'].items())]:
            lines.append(f"| {k} | {x['real']:.4f} | {x['mean']:.4f} | {x['delta']:+.4f} | {100*x['quota']['real']:.2f} | {100*x['quota']['mean']:.2f} | "+' | '.join(f"{100*x[m]:.2f}" for m in ['early','direct','combined','late'])+' |')
        extra=r.get('strict')
        if extra:
            lines+=['',f"Строгая проверка на весах с полным совпадением раннего ответа, интенсивности и прогноза направления. Исключено {len(extra['excluded'])} чекпойнтов ({', '.join(extra['excluded']) or 'нет'}). AUROC {extra['pooled']['real']:.4f} против {extra['pooled']['mean']:.4f}, Δ {extra['pooled']['delta']:+.4f} [{extra['ci'][0]:+.4f}, {extra['ci'][1]:+.4f}]."]
        lines+=['']
    lines+=['Интервалы по общим группам вопросов с экспоненциальными весами при фиксированных ячейках и сдвигах. Предыдущие тайминги H100 этот контроль не заменяет. В квоте 32 из 96 сортируем по произведению балла интенсивности и (2 × условная оценка − 1). Правило исключения расхождений определено после обнаружения изменённых ранних ответов на Huginn. Другой аппаратный запуск может давать отличающиеся ответы даже с теми же весами. Восстановление приоритета из баллов может давать различия при численных ничьих. Прямое чтение и его сумма с логитами разрешают самостоятельно заменить ответ и не требуют дополнительного цикла. Их точность приводится для понимания механизма. Время прямого чтения отдельно не измерялось.']
    (R/'REPORT.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':
    shadow=dataset(53)
    res={n:evaluate(n,shadow) for n in (50,52)}
    for n,r in res.items():
        if len(r['drift'])<22:r['strict']=evaluate(n,shadow,True)
    (R/'results.json').write_text(json.dumps(res,allow_nan=False,indent=2))
    render(res)
