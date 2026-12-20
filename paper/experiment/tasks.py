"""Same question and readout, one extra cached recurrent transition. Labels only on calibration."""
from pathlib import Path
import json,time,random
import torch
import numpy as np
ROOT=Path(__file__).resolve().parent
import timing as base
from timing import backend
from predict import METHODS,setup,route,calibrate_text
import parts
from gain import train_gain,gain_ridge
from predict import evidence

def batch(rows,width=None):
    lens=[len(x[0]) for x in rows]
    if width is None:width=max(lens)
    ids=torch.tensor([p+[0]*(width-len(p)) for p,_,_ in rows],device='cuda')
    return ids,torch.arange(len(rows),device='cuda'),torch.tensor(lens,device='cuda')-1,torch.tensor([a for _,a,_ in rows],device='cuda'),torch.tensor([pos for _,_,pos in rows],device='cuda')

def read(head,h,letters):
    return head(h.float()).gather(1,letters).float()

def cached(tag,net,run,b,depths,previous=None):
    ids,ri,pos,letters=b
    saved=[]
    if tag=='ink':
        hs=net(ids,ri,pos,depths=depths,cache=saved,resume=previous)
    elif tag=='recsmol':
        levels=depths if previous is None else [1]
        hs=run(ids,ri,pos,levels,cache=saved,resume=None if previous is None else previous[0])
    elif tag.startswith(('ouro','think')):
        assert previous is not None
        x=previous[0]
        for j in range(net.start,net.last+1):x=net.layer(x,j)
        hs=net.read(x)[ri,pos].unsqueeze(1)
    else:
        if previous is None:
            prepared=net.prepare(ids);e=prepared[0] if isinstance(prepared,tuple) else prepared
            levels=depths;resume=None
        else:
            e,resume=previous
            levels=[1]
            if hasattr(net,'_stack'):
                angle=torch.outer(torch.arange(ids.size(1),device=ids.device,dtype=torch.float32),net.freq)
                prepared=(e,ids,angle.cos(),angle.sin())
            else:prepared=e
        if hasattr(net,'states'):
            it=net.states(prepared,None,levels,cache=saved,resume=resume)
        else:
            it=(x for i,x in enumerate(net.steps(prepared,None,max(levels),cache=saved,resume=resume),1) if i in levels)
        hs=torch.stack([x[ri,pos] for x in it],1)
        saved.insert(0,e)
    return hs,saved

def indices(b):
    pos=torch.cat((b[2][:,None],b[4]),1)
    return b[1][:,None].expand_as(pos).reshape(-1),pos.reshape(-1)

def early(tag,net,run,head,b,e,two):
    ids,ri,pos,letters=b[:4]
    with_text=two==2
    hidden_pair=two==3
    two=two==1
    if with_text:
        ri,pos=indices(b)
    b=(ids,ri,pos,letters)
    depths=[e-1,e] if two or hidden_pair else [e]
    if tag.startswith(('ouro','think')):
        out=[x for i,x in enumerate(net.steps(net.prepare(ids),None,e),1) if i in depths]
        hs=torch.stack([x[ri,pos] for x in out],1)
        saved=[out[-1]]
    else:hs,saved=cached(tag,net,run,b,depths)
    o=hs[:,0] if hidden_pair else None
    if with_text:
        v=hs.reshape(len(ids),letters.size(1)+1,1,-1)
        hs=v[:,0]
        o=v[:,1:,0]
    return read(head,hs[:,-1],letters),read(head,hs[:,0],letters) if two==1 else None,saved,hs[:,-1],o

def load_panel(rows):
    width=max(len(x[0]) for x in rows)
    return [batch(rows[i:i+8],width) for i in range(0,len(rows),8)]

def calibrate(rows,netrun,head,e):
    samples=[];states=[];options=[]
    for i in range(0,len(rows),96):
        g=rows[i:i+96]
        values=[];hidden=[];opt=[]
        for j in range(0,len(g),8):
            b=batch([a for a,_ in g[j:j+8]])
            hs=netrun(b[0],*indices(b),[e-1,e,e+1]).reshape(len(b[0]),b[3].size(1)+1,3,-1)
            opt.append(hs[:,1:,1].contiguous())
            hs=hs[:,0].contiguous()
            hidden.append(hs[:,1]);values.append(torch.stack([read(head,h,b[3]) for h in hs.unbind(1)],1))
        old,z,late=torch.cat(values).unbind(1)
        y=torch.tensor([y for _,y in g],device='cuda')
        options.append(torch.cat(opt));states.append(torch.cat(hidden));samples.append((z,old,late,y))
    return samples,states,options
@torch.inference_mode()
def execute(tag,config,files,done,save,mode="main",offset=0,netrun=None):
    start=time.monotonic()
    load=lambda f:json.loads((ROOT/f).read_bytes())
    payload=load('payload.json')
    net,run,head=netrun if netrun is not None else backend(tag,payload).network(tag,config,files)
    e=config['depths'][1]+offset;h=config['tokenizer_hash']
    trainrows=[(r['tokens'][h],r['gold']) for r in load('train.json')]
    assert str(torch.__version__)=='2.14.1+cu130' and torch.version.cuda=='13.0'
    assert torch.cuda.get_device_properties(0).total_memory>76e9
    sampleset,forward=base.timer(lambda:calibrate(trainrows,run,head,e))
    samples,states,options=sampleset
    if mode=="calibration":
        assert len(samples)==18
        panels=[]
        for z,old,late,y in samples:
            assert z.shape==late.shape and z.size(0)==96 and torch.isfinite(z).all() and torch.isfinite(late).all()
            panels.append(dict(z=z.float().tolist(),b=late.argmax(1).tolist()))
        save(tag+'_trajectory',dict(tag=tag,depths=[e,e+1],panels=panels,forward_ms=forward),start)
        return
    if mode=="probe":
        probe=calibrate_text(samples,states,options)
        del sampleset,samples,states,options
        fp,store,records=parts.restore(tag)
        panels=load('prompts.json')
        import hashlib
        for task in sorted(panels):
            if task in records:continue
            panel=panels[task]
            batches=load_panel(panel['tokens'][h])
            zlist=[];hs=[];os=[]
            for b in batches:
                z,_,cache,x,o=early(tag,net,run,head,b,e,2)
                zlist.append(z);hs.append(x);os.append(o)
                del cache
            z=torch.cat(zlist).float()
            v=(evidence(torch.cat(os),torch.cat(hs))@probe).float()
            assert z.shape==v.shape and z.shape[0]==96 and torch.isfinite(z).all() and torch.isfinite(v).all()
            digest=hashlib.sha256(z.cpu().numpy().tobytes()+v.cpu().numpy().tobytes()).hexdigest()
            records[task]=dict(ids=panel['row_ids'],z=z.tolist(),v=v.tolist(),sha=digest,early=z.argmax(1).tolist(),direct=(z+v).argmax(1).tolist())
            parts.save(tag,task,records[task],fp,store)
        save(tag+'_trajectory',dict(tag=tag,depths=[e],tasks=records,calibration_count=len(trainrows)),start)
        return
    fit,fitms=base.timer(lambda:setup(samples,states))
    probe,probems=base.timer(lambda:calibrate_text(samples,states,options))
    weights=(fit,probe)
    groups=[r['group'] for r in load('train.json')]
    (gain,info),gainms=base.timer(lambda:train_gain(samples,states,options,groups))
    info['params']={k:x.tolist() for k,x in zip(('mean','inv_sd','coef','intercept'),gain)}
    del sampleset,samples,states,options
    heads=load('heads.json');head_params=heads['params'][heads['family'][tag]]
    assert tag not in head_params['sources'] and all(heads['family'][k]!=heads['family'][tag] for k in head_params['sources'])
    weights=(*weights,*(torch.tensor(head_params[k],device='cuda',dtype=torch.float32) for k in ('beta','zero','platt')))
    fp,store,records=parts.restore(tag)
    panels=load('prompts.json')
    if mode=='depth':
        design=json.loads((Path(__file__).parent/'depth.json').read_bytes())
        assert design['depths'][tag]+offset==e
        panels={task:panels[task] for task in design['tasks']}
    assert len(panels)==(20 if mode in ('depth','quartz') else 100)
    pilot=load('pilot.json')[h]
    torch.cuda.reset_peak_memory_stats()
    for task in ['warmup']+sorted(panels):
        if task in records:continue
        if task=='warmup':
            batches=[batch([pilot['tokens']]*8,pilot['width']) for i in range(12)]
        else:
            panel=panels[task]
            batches=load_panel(panel['tokens'][h])
        def initial(two):
            result=[early(tag,net,run,head,b,e,two) for b in batches]
            z=torch.cat([v[0] for v in result])
            old=torch.cat([v[1] for v in result]) if two==1 else None
            state=[torch.cat(s) for s in zip(*(v[2] for v in result))]
            data=[torch.cat([b[j] for b in batches]) for j in (0,2,3)]
            return z,old,state,data,[v[3] for v in result],[v[4] for v in result]
        def step(ix,state,data):
            ids,pos,letters=[x.index_select(0,ix) for x in data]
            b=(ids,batches[0][1][:len(ix)],pos,letters)
            hs,_=cached(tag,net,run,b,[e+1],[x.index_select(0,ix) for x in state])
            return read(head,hs[:,0],letters)
        def standalone(name):
            zs=[];hs=[];os=[]
            for b in batches:
                if name=='direct':
                    v=run(b[0],*indices(b),[e]).reshape(len(b[0]),b[3].size(1)+1,-1)
                    x=v[:,0];hs.append(x);os.append(v[:,1:])
                else:x=run(*b[:3],[e+int(name=='full')])[:,0]
                zs.append(read(head,x,b[3]))
            z=torch.cat(zs)
            if name=='direct':z=z+evidence(torch.cat(os),torch.cat(hs))@probe
            return z,z.argmax(1).tolist()
        rng=random.Random('RFR-confirm-v1/'+tag+'/'+task)
        import hashlib,base64
        capture={}
        def trial(keep=False):
            runs={};single={};timeline=[];mismatches={};maxdev=0.
            def compare(name,a,b):
                nonlocal maxdev
                d=float((a-b).abs().max())
                assert np.isfinite(d)
                maxdev=max(d,maxdev)
                ix=(a.argmax(1)!=b.argmax(1)).nonzero().flatten().tolist()
                if ix:mismatches[name]=ix
            # Untimed common references. No routing function consumes these tensors.
            z0,_,st,da,hidden,opts=initial(2)
            combined=z0+evidence(torch.cat(opts),torch.cat(hidden))@probe
            ix=torch.arange(96,device=z0.device)
            late=torch.cat([step(i,st,da) for i in ix.split(8)])
            del st,da,hidden,opts
            schedule=['early','direct','full',0,2];rng.shuffle(schedule)
            for phase in schedule:
                if isinstance(phase,str):
                    (logits,pred),wall=base.timer(lambda:standalone(phase))
                    compare(phase,logits,{'early':z0,'direct':combined,'full':late}[phase])
                    single[phase]=dict(ms=wall,pred=pred)
                    timeline.append(phase)
                    continue
                (z,old,state,data,hidden,options),dur=base.timer(lambda:initial(phase))
                compare('early'+str(phase),z,z0)
                methods=['top1','forecast','margin'] if phase==0 else ['risk','mix','gain_ridge']
                rng.shuffle(methods)
                for m in methods:
                    timeline.append(m)
                    def rank():
                        if m=='top1':p=-z.softmax(1).amax(1)
                        elif m=='gain_ridge':p=gain_ridge(z,torch.cat(hidden),torch.cat(options),fit[2],probe,gain)
                        else:p=route(z,old,torch.cat(hidden) if m!='margin' else None,torch.cat(options) if phase==2 else None,weights,m)
                        return p,p.argsort(descending=True,stable=True),z.argmax(1).tolist()
                    (p,idx,pred),rankms=base.timer(rank)
                    assert torch.isfinite(p).all()
                    out=[];ts=[];post=[]
                    for j in range(0,64,8):
                        def cont():
                            value=step(idx[j:j+8],state,data)
                            return value,value.argmax(1).tolist()
                        (value,y),ms=base.timer(cont)
                        post.append(value);out.extend(y);ts.append(ms)
                    compare(m,torch.cat(post),late[idx[:64]])
                    runs[m]=dict(early=pred,late=out,order=idx.tolist(),score=p.tolist(),early_ms=dur+rankms,rank_ms=rankms,chunk_ms=ts)
                if keep and phase==2:
                    # Use the very tensors passed to risk. This work is outside all timers.
                    v=(evidence(torch.cat(options),torch.cat(hidden))@probe).float()
                    assert v.shape==z.shape and z.size(0)==96 and not capture
                    assert torch.isfinite(v).all() and torch.isfinite(z).all()
                    compare("shared_direct",z+v,combined)
                    buf=torch.stack((z.float(),v)).contiguous().cpu().numpy().astype("<f4",copy=False).tobytes()
                    capture.update(zv=base64.b64encode(buf).decode("ascii"),
                                   sha=hashlib.sha256(buf).hexdigest())
                    del v
                del state,data,hidden,options
            return dict(runs=runs,single=single,sequence=timeline,cache_error=maxdev,errors=mismatches,combined=combined.argmax(1).tolist(),cached=late.argmax(1).tolist(),early=z0.argmax(1).tolist())
        if task=='warmup':
            warm=trial()
            warm.update(width=pilot['width'],pilot=pilot['id'],peak=torch.cuda.max_memory_allocated(),capacity=torch.cuda.get_device_properties(0).total_memory)
            print('RFR warmup',tag,warm['width'],warm['peak'],flush=True)
            continue
        records[task]=dict(ids=panel['row_ids'],width=int(batches[0][0].shape[1]),runs=[trial(keep=mode=="repeat" and i==1) for i in range(3)],**capture)
        if mode=="repeat":assert "zv" in records[task]
        parts.save(tag,task,records[task],fp,store)
    save(tag+'_trajectory',dict(tag=tag,depths=[e,e+1],tasks=records,warm=warm,gain=info,
        setup_ms=dict(calibration_forward=forward,setup=fitms,probe=probems,gain=gainms),calibration_count=len(trainrows)),start)

def answer(tag,config,files,done,save):
    return execute(tag,config,files,done,save)
