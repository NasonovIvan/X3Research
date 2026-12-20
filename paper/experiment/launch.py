"""Run one checkpoint against inputs reconstructed for its tokenizer."""
import json,sys,gzip
from pathlib import Path
import torch
import tasks
def weight_paths(tag,wd,p):
 paths=[wd/k for k in p['weights'][tag]]
 if not all(path.exists() for path in paths):
    # The root downloader keeps the original shard names.
    catalog=Path(__file__).resolve().parents[2]/"weights.json"
    rec=json.loads(catalog.read_bytes())[tag]
    entries=[rec['converted']] if 'converted' in rec else rec['sources']
    paths=[wd/entry['name'] for entry in entries]
 assert len(paths)==len(p['weights'][tag])
 for file,meta in zip(paths,p['weights'][tag].values(),strict=True):
    if 'bytes' in meta:assert file.stat().st_size==meta['bytes']
    if 'sha256' in meta:
        import hashlib
        with file.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==meta['sha256']
 return paths

def run(tag,wd,inputs,out,worker=tasks):
 root=Path(__file__).resolve().parent
 p=json.loads((root/'payload.json').read_text())
 cfg=p['models'][tag]
 paths=weight_paths(tag,wd,p)
 h=cfg["tokenizer_hash"]
 if h not in json.loads((inputs/"train.json").read_bytes())[0]["tokens"]:
    raise ValueError(f"Prepare the input folder with tokenizer {h}")
 for name in ('heads.json','payload.json'):
    (inputs/name).write_bytes((root/name).read_bytes())
 worker.ROOT=inputs
 out.mkdir(parents=True,exist_ok=True)
 def emit(name,obj,started):
    target=out/(name+'.json.gz')
    partial=target.with_suffix('.partial')
    with gzip.open(partial,'wt') as f:json.dump(obj,f,allow_nan=False)
    partial.replace(target)
 worker.answer(tag,cfg,paths,{},emit)
if __name__=='__main__':
 if len(sys.argv)!=5:raise SystemExit('launch.py TAG WEIGHT_FOLDER INPUT_FOLDER OUTPUT_FOLDER')
 run(sys.argv[1],*map(Path,sys.argv[2:]))
