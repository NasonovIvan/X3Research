"""Reconstruct local calibration and evaluation inputs from user-provided benchmark files."""
from pathlib import Path
import hashlib,json,csv,zipfile,random,re,unicodedata,sys
from tokenizers import Tokenizer
root=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_bytes())
def rows(p):return [json.loads(v) for v in p.read_text().splitlines() if v]
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(s):return sha(s.encode())
def words(s):return re.findall(r'[^\W_]+',unicodedata.normalize('NFKC',s).casefold())
def key(s):return digest(' '.join(words(s)))
def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(',',':')))
def clean(x):return ' '.join(re.sub(r'\[.*?\]', '',x.replace(' [title]', '. ')).split())
def norm(s):return ' '.join(s.split())
def qfmt(q,opts):return q.strip()+'\n'+'\n'.join(f'{a}. {v}' for a,v in zip('ABCDE',opts))+'\nAnswer:'
def tokenrow(tok,p,n,positions=None):
 e=tok.encode(p,add_special_tokens=False)
 letters=[]
 for c in 'ABCDE'[:n]:
    v=tok.encode(p+' '+c,add_special_tokens=False).ids
    assert v[:-1]==e.ids
    letters.append(v[-1])
 if positions is None:
    bounds=[p.rindex('\n'+c+'. ') for c in 'ABCDE'[1:n]]+[p.rindex('\nAnswer:')]
    positions=[max(i for i,(l,r) in enumerate(e.offsets) if l<k) for k in bounds]
 return [e.ids,letters,positions]
def inputs(src):
 d={k:rows(src/(k+'.jsonl')) for k in ['mmlu','social','hellaswag','wino']}
 d['cosmos']=list(csv.DictReader((src/'cosmos.csv').open()))
 test={}
 for task,l in d.items():
    for i,r in enumerate(l):
        if task=='hellaswag':uid=str(r['ind']);q=clean(r['ctx']);o=list(map(clean,r['endings']))
        if task=='social':uid=str(i);q=norm(r['context']+' '+r['question']);o=[norm(r['answer'+k]) for k in 'ABC']
        if task=='wino':uid=str(i);q=norm(r['sentence']);o=[r['option1'].strip(),r['option2'].strip()]
        if task=='mmlu':uid=str(i);q=norm(r['question']);o=list(map(norm,r['choices']))
        if task=='cosmos':uid=r['id'];q=r['context'].strip()+'\n'+r['question'].strip();o=[r['answer'+str(j)] for j in range(4)]
        rid='rfr/'+task+'/'+uid
        if task!='cosmos':random.Random('RFR-permutation-v1/'+rid).shuffle(o)
        text=qfmt(q,o);test[rid,digest(text)]=(text,len(o))
 train={}
 with zipfile.ZipFile(src/'openbookqa.zip') as ar:
    ob=[json.loads(l) for l in ar.read('OpenBookQA-V1-Sep2018/Data/Main/train.jsonl').splitlines() if l]
 for task,l in [('openbook',ob),('csqa',rows(src/'csqa_train.jsonl'))]:
    for r in l:
        o=r['question']['choices'];g=[str(t['label']) for t in o].index(str(r['answerKey']))
        train[task,str(r['id'])]=(r['question']['stem'],[norm(t['text']) for t in o],g)
 for i,r in enumerate(read(src/'sciq_test.json')):
    train['sciq',str(i)]=(r['question'],list(map(norm,[r['correct_answer']]+[r['distractor'+str(j)] for j in (1,2,3)])),0)
 for i,(r,y) in enumerate(zip(rows(src/'piqa_dev.jsonl'),(src/'piqa_dev-labels.lst').read_text().splitlines(),strict=True)):
    train['piqa',str(i)]=(r['goal'],[norm(r['sol1']),norm(r['sol2'])],int(y))
 return train,test
def build(src,tf,dest):
 train,test=inputs(src)
 h=sha(tf.read_bytes());tok=Tokenizer.from_file(str(tf)); m=read(root/'manifest.json')
 expected=read(root/'fingerprints.json')[h]
 def check(x,k):assert digest(json.dumps(x,sort_keys=True,separators=(',',':')))==expected[k],k
 tr=[]
 for rec in read(root/'calibration_ids.json'):
    if 'synthetic' in rec:
        row=rec['synthetic'][h];g=rec['target']
    else:
        task,uid=rec['task'],rec['id']
        q,o,g=train[task,uid];ix=list(range(len(o)))
        if task in ('sciq','piqa'):random.Random(rec['seed']+'-position/'+key(q)).shuffle(ix)
        row=tokenrow(tok,qfmt(q,[o[i] for i in ix]),len(ix),rec['positions'][h])
        g=ix.index(g)
    tr.append(dict(tokens={h:row},gold=g,group=rec['group']))
 check(tr,'train')
 panels={}
 for r in m:
    t=panels.setdefault(r['batch'],dict(row_ids=[],tokens={h:[]}))
    p,n=test[r['id'],r['sha']]
    t['row_ids'].append(r['id']);t['tokens'][h].append(tokenrow(tok,p,n))
 check(panels,'test')
 pil=read(root/'pilot_ids.json')[h]
 p,n=test['rfr/cosmos/'+pil['id'],pil['sha']]
 pilot={h:dict(id=pil['id'],width=pil['width'],tokens=tokenrow(tok,p,n))}
 check(pilot,'warm')
 if dest is not None:
    dest.mkdir(exist_ok=True,parents=True)
    for k,obj in [('train',tr),('prompts',panels),('pilot',pilot)]:save(dest/(k+'.json'),obj)
 print(h,len(tr),len(m),'matched',flush=True)
if __name__=='__main__':
 if len(sys.argv)!=4:raise SystemExit('prepare.py SOURCE_FOLDER TOKENIZER_JSON OUTPUT_FOLDER')
 build(*map(Path,sys.argv[1:]))
