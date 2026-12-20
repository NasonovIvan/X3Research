"""Create feature-only SRR inputs from local repeat and calibration runs."""
import gzip
import json
from pathlib import Path
import sys
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "data/srr"))
from srr import features


def read(path):
    return json.loads(path.read_bytes())


def extract(repeat, calibration, prepared, out):
    assert (repeat / "protocol.txt").read_text().strip() == "repeat"
    assert (calibration / "protocol.txt").read_text().strip() == "calibration"
    if out.resolve() in (repeat.resolve(), (repeat/"analysis").resolve(), (HERE.parent/"data/srr").resolve()):
        raise ValueError("Choose a dedicated output folder for new SRR fits")
    out.mkdir(exist_ok=True, parents=True)
    payload = read(HERE / "payload.json")["models"]
    fp = read(HERE / "fingerprints.json")
    with np.load(repeat / "analysis/direct.npz",allow_pickle=False) as data:
        models, tasks = data["models"], data["tasks"]
        assert models.tolist() == sorted(payload) and len(tasks)==100
        cal, test, targets = [], [], []
        task = torch.arange(6).repeat_interleave(96).repeat(3)
        z_eval = data["z"]
        for i, tag in enumerate(models):
            h = payload[tag]["tokenizer_hash"]
            inputs = prepared / h
            tr = read(inputs/"train.json")
            panels = read(inputs/"prompts.json")
            for key, obj in [("train",tr),("test",panels)]:
                import hashlib
                assert hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(",",":")).encode()).hexdigest()==fp[h][key]
            assert sorted(panels)==tasks.tolist() and len(tr)==1728
            with gzip.open(calibration/(tag+"_trajectory.json.gz"),"rt") as f:
                rec = json.load(f)
            d = payload[tag]["depths"][1]
            assert rec["tag"]==tag and rec["depths"]==[d,d+1] and len(rec["panels"])==18
            early = torch.full((1728,5),-torch.inf,dtype=torch.float32)
            late = torch.empty(1728,dtype=torch.long)
            for j, panel in enumerate(rec["panels"]):
                idx = slice(j*96,(j+1)*96)
                z = torch.tensor(panel["z"],dtype=torch.float32)
                assert z.shape[0]==96 and z.isfinite().all()
                assert all(len(row["tokens"][h][1])==z.size(1) for row in tr[idx])
                early[idx,:z.size(1)] = z
                late[idx] = torch.tensor(panel["b"])
                assert ((late[idx]>=0)&(late[idx]<z.size(1))).all()
            y = torch.tensor([row["gold"] for row in tr])
            targets.append((late==y).to(torch.int8)-(early.argmax(1)==y).to(torch.int8))
            length = torch.tensor([len(row["tokens"][h][0]) for row in tr])
            cal.append(features(early,length,task))
            length = torch.tensor([len(x[0]) for t in tasks for x in panels[t]["tokens"][h]])
            test.append(features(torch.from_numpy(z_eval[i].reshape(-1,4)),length,torch.full((9600,),-1)))
        for name, rows, extra in [("calibration",cal,dict(target=torch.stack(targets).numpy())),("test_inputs",test,{})]:
            numeric, category = zip(*rows)
            np.savez_compressed(out/(name+".npz"),numeric=torch.stack(numeric).numpy(),
                                category=torch.stack(category).numpy(),**extra)
        # Outcomes are consumed separately by replay.py after fitting.
        corr = data["correct"]
        np.savez_compressed(out/"observations.npz",models=models,family=data["family"],
                            task=[t.rsplit("_",1)[0] for t in tasks],
                            ranks=data["ranks"][:,:,1][:,:,[0,4,5,1]],
                            early=corr[:,:,0].astype(bool),late=corr[:,:,2].astype(bool))


if __name__=="__main__":
    extract(*map(Path,sys.argv[1:]))
