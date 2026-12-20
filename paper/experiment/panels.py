"""Reconstruct the initial four tasks and QuaRTz in recorded order. No labels."""
from pathlib import Path
import json,csv,hashlib,re,sys
def clean(x):return ' '.join(re.sub(r'\[.*?\]', '',x.replace(' [title]', '. ')).split())
def norm(s):return ' '.join(s.split())
def prompt(q,options):
    return q.strip()+'\n'+'\n'.join(f'{a}. {v}' for a,v in zip('ABCD',options))+'\nAnswer:'
def reconstruct(index,files):
    items={}
    for task,path in files.items():
        for i,line in enumerate(path.open()):
            r=json.loads(line)
            uid=str(i)
            if task=='hellaswag':uid=str(r['ind']);q=clean(r['ctx']);o=list(map(clean,r['endings']))
            elif task=='social':q=norm(r['context']+' '+r['question']);o=[norm(r['answer'+k]) for k in 'ABC']
            elif task=='wino':q=norm(r['sentence']);o=[r['option1'].strip(),r['option2'].strip()]
            elif task=='mmlu':q=norm(r['question']);o=list(map(norm,r['choices']))
            elif task=='quartz':uid=r['id'];q=norm(r['question']);o=list(map(norm,r['choices']['text']))
            else:raise ValueError(task)
            items.setdefault((task,str(uid)),[]).append((q,o))
    batches={}
    for row in csv.DictReader(index.open()):
        batch=row['batch']
        # HellaSwag ind is not unique. Resolve it by the full prompt digest.
        candidates=items[batch.rsplit('_',1)[0],row['source_id']]
        matches={prompt(q,[o[int(i)] for i in row['option_order']]) for q,o in candidates}
        matches=[t for t in matches if hashlib.sha256(t.encode()).hexdigest()==row['prompt_sha256']]
        assert len(matches)==1, (batch,row['source_id'],row['position'])
        text=matches[0]
        block=batches.setdefault(batch,[])
        assert len(block)==int(row['position'])
        block.append(text)
    assert len(batches)==100 and all(len(b)==96 for b in batches.values())
    return batches
if __name__=='__main__':
    source=Path(sys.argv[1])
    index=Path(__file__).resolve().parents[1]/'data/panel_index.csv'
    inputs={k:source/(k+'.jsonl') for k in ('mmlu','hellaswag','social','wino','quartz')}
    print('Verified batches:',len(reconstruct(index,inputs)))
