"""Independent local runs using the same fixed calibration and recurrent backend."""
from pathlib import Path
import json
import sys
import launch
import tasks

ROOT = Path(__file__).resolve().parent


def answer(tag,config,files,done,save):
    tasks.ROOT = inputs
    if mode != "depth":
        tasks.execute(tag,config,files,done,save,mode)
        return
    design = json.loads((ROOT/"depth.json").read_bytes())
    index = design["tags"].index(tag)
    order = [-1,1] if index % 2 == 0 else [1,-1]
    payload = json.loads((ROOT/"payload.json").read_bytes())
    net = tasks.backend(tag,payload).network(tag,config,files)
    def remember(name,obj,started):
        result[str(shift)] = obj
    result = {}
    for shift in order:
        tasks.execute(tag,config,files,done,remember,mode,shift,net)
    save(tag+"_trajectory",dict(tag=tag,order=order,shifts=result),0)


if __name__=="__main__":
    mode, tag = sys.argv[1:3]
    assert mode in ("probe","quartz","depth","repeat","calibration")
    wd, inputs, out = map(Path,sys.argv[3:])
    out.mkdir(exist_ok=True,parents=True)
    stamp = out/"protocol.txt"
    if stamp.exists() and stamp.read_text().strip() != mode:
        raise ValueError("Use a separate output folder per protocol")
    stamp.write_text(mode+"\n")
    launch.run(tag,wd,inputs,out,worker=sys.modules[__name__])
