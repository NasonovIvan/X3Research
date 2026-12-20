"""Reconstruct test targets only in the scoring directory after inference."""
import sys
from prepare import *
def generate(src,dest):
 manifest=read(root/'manifest.json')
 refs={r['id']:r for r in manifest}
 gold={}
 for t in ['mmlu','social','hellaswag','wino','cosmos']:
    data=rows(src/(t+'.jsonl')) if t!='cosmos' else list(csv.DictReader((src/'cosmos.csv').open()))
    for i,r in enumerate(data):
        uid=str(i)
        if t=='mmlu':g=int(r['answer']);n=4
        if t=='social':g=int(r['label'])-1;n=3
        if t=='wino':g=int(r['answer'])-1;n=2
        if t=='hellaswag':uid=str(r['ind']);g=int(r['label']);n=4
        if t=='cosmos':uid=r['id'];g=int(r['label']);n=4
        rid='rfr/'+t+'/'+uid
        if rid not in refs:continue
        if t=='hellaswag':
            o=list(map(clean,r['endings']))
            random.Random('RFR-permutation-v1/'+rid).shuffle(o)
            if digest(qfmt(clean(r['ctx']),o))!=refs[rid]['sha']:continue
        ix=list(range(n))
        if t!='cosmos':random.Random('RFR-permutation-v1/'+rid).shuffle(ix)
        gold.setdefault(refs[rid]['batch'],{})[rid]={'gold':ix.index(g)}
 assert len(gold)==100 and all(len(v)==96 for v in gold.values())
 save(dest/'gold.json',gold)
if __name__=='__main__':generate(*map(Path,sys.argv[1:]))
