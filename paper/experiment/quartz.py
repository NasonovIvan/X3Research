"""Reconstruct the frozen QuaRTz selection. Keep keys outside the inference input."""
from prepare import read, rows, digest, norm, qfmt, tokenrow, sha, save, root
from tokenizers import Tokenizer
from pathlib import Path
import random, json, sys


def build(src, tokenizer, prepared, dest):
    tok = Tokenizer.from_file(str(tokenizer))
    h = sha(tokenizer.read_bytes())
    data = {str(r["id"]):r for r in rows(src)}
    batch, gold = {}, {}
    for rec in read(root / "quartz.json"):
        uid, name = rec["id"], rec["batch"]
        row = data[uid.split("/",1)[1]]
        options = list(map(norm,row["choices"]["text"]))
        assert row["choices"]["label"] == ["A","B"]
        order = [0,1]
        random.Random("RFR-permutation-v1/"+uid).shuffle(order)
        prompt = qfmt(norm(row["question"]),[options[i] for i in order])
        assert digest(prompt) == rec["sha"]
        item = batch.setdefault(name,dict(row_ids=[],tokens={h:[]}))
        item["row_ids"].append(uid)
        item["tokens"][h].append(tokenrow(tok,prompt,2))
        gold.setdefault(name,{})[uid] = dict(gold=order.index("AB".index(row["answerKey"])))
    assert digest(json.dumps(batch,sort_keys=True,separators=(",",":"))) == read(root/"quartz_hashes.json")[h]
    if prepared.resolve() == dest.resolve():
        raise ValueError("Choose a dedicated folder for QuaRTz")
    pilot = read(prepared/"pilot.json")
    pilot[h]["width"] = max(pilot[h]["width"],max(len(x[0]) for b in batch.values() for x in b["tokens"][h]))
    dest.mkdir(exist_ok=True,parents=True)
    save(dest/"prompts.json",batch)
    save(dest/"pilot.json",pilot)
    save(dest/"train.json",read(prepared/"train.json"))
    save(dest.parent/"gold.json",gold)


if __name__=="__main__":
    build(*map(Path,sys.argv[1:]))
