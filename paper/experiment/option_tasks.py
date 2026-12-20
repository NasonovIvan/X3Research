"""Same question and readout, one extra cached recurrent transition. Labels only on calibration."""
from pathlib import Path
import json,time,random
import torch
import numpy as np
ROOT=Path(__file__).resolve().parent
import timing as base
from timing import backend
from option_predict import METHODS,setup,route,calibrate_text
import parts
from gain import train_gain,gain_ridge
from option_predict import evidence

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

def calibrate(rows,netrun,head,e,with_options=True):
    samples=[];states=[];options=[]
    for i in range(0,len(rows),96):
        g=rows[i:i+96]
        values=[];hidden=[];opt=[]
        for j in range(0,len(g),8):
            b=batch([a for a,_ in g[j:j+8]])
            if with_options:
                hs=netrun(b[0],*indices(b),[e-1,e,e+1]).reshape(len(b[0]),b[3].size(1)+1,3,-1)
                opt.append(hs[:,1:,1].contiguous())
                hs=hs[:,0].contiguous()
            else:
                hs=netrun(*b[:3],[e-1,e,e+1]).contiguous()
            hidden.append(hs[:,1]);values.append(torch.stack([read(head,h,b[3]) for h in hs.unbind(1)],1))
        old,z,late=torch.cat(values).unbind(1)
        y=torch.tensor([y for _,y in g],device='cuda')
        options.append(torch.cat(opt) if opt else None);states.append(torch.cat(hidden));samples.append((z,old,late,y))
    return samples,states,options
@torch.inference_mode()
def answer(tag,config,files,done,save):
    start=time.monotonic()
    load=lambda f:json.loads((ROOT/f).read_bytes())
    payload=load('payload.json')
    net,run,head=backend(tag,payload).network(tag,config,files)
    e=config['depths'][1];h=config['tokenizer_hash']
    trainrows=[(r['tokens'][h],r['gold']) for r in load('train.json')]
    assert str(torch.__version__)=='2.14.1+cu130' and torch.version.cuda=='13.0'
    assert torch.cuda.get_device_properties(0).total_memory>76e9
    sampleset,forward=base.timer(lambda:calibrate(trainrows,run,head,e))
    samples,states,options=sampleset
    fit,fitms=base.timer(lambda:setup(samples,states))
    probe,probems=base.timer(lambda:calibrate_text(samples,states,options))
    weights=(fit,probe)
    del sampleset,samples,states,options
    (bare,hidden,_),forward0=base.timer(lambda:calibrate(trainrows,run,head,e,False))
    fit0,fitms0=base.timer(lambda:setup(bare,hidden))
    # Common heads must be numerically consistent. Always use identical fit tensors.
    for j in (2,3):
        for a,b in zip(fit[j],fit0[j],strict=True):
            torch.testing.assert_close(a,b,rtol=1e-4,atol=1e-5)
    del bare,hidden,fit0
    heads=load('heads.json');head_params=heads['params'][heads['family'][tag]]
    assert tag not in head_params['sources'] and all(heads['family'][k]!=heads['family'][tag] for k in head_params['sources'])
    weights=(*weights,*(torch.tensor(head_params[k],device='cuda',dtype=torch.float32) for k in ('beta','zero','platt')))
    control_weights=(fit,None,None,None,torch.tensor(head_params['no_option'],device='cuda',dtype=torch.float32))
    fp,store,records=parts.restore(tag)
    panels=load('prompts.json')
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
        rng=random.Random('RFR-confirm-v1/'+tag+'/'+task)
        def trial():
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
            ordinary=route(z0,None,torch.cat(hidden),torch.cat(opts),weights,'risk')
            reduced=route(z0,None,torch.cat(hidden),None,control_weights,'control')
            ix=torch.arange(96,device=z0.device)
            late=torch.cat([step(i,st,da) for i in ix.split(8)])
            del st,da,hidden,opts
            schedule=['full',0,2];rng.shuffle(schedule)
            for phase in schedule:
                if phase=='full':
                    def standalone():
                        v=torch.cat([read(head,run(*b[:3],[e+1])[:,0],b[3]) for b in batches])
                        return v,v.argmax(1).tolist()
                    (logits,pred),wall=base.timer(standalone)
                    compare('full',logits,late)
                    single['full']=dict(ms=wall,pred=pred)
                    timeline.append('full')
                    continue
                (z,old,state,data,hidden,options),dur=base.timer(lambda:initial(phase))
                compare('early'+str(phase),z,z0)
                methods=['control','margin'] if phase==0 else ['risk']
                rng.shuffle(methods)
                for m in methods:
                    timeline.append(m)
                    def rank():
                        p=route(z,old,torch.cat(hidden) if m!='margin' else None,torch.cat(options) if phase==2 else None,
                                control_weights if m=='control' else weights,m)
                        return p,p.argsort(descending=True,stable=True),z.argmax(1).tolist()
                    (p,idx,pred),rankms=base.timer(rank)
                    assert p.dtype==torch.float32 and torch.isfinite(p).all()
                    if m!='margin':
                        assert torch.equal(p,ordinary if m=='risk' else reduced)
                    out=[];ts=[];post=[]
                    for j in range(0,64,8):
                        def cont():
                            value=step(idx[j:j+8],state,data)
                            return value,value.argmax(1).tolist()
                        (value,y),ms=base.timer(cont)
                        post.append(value);out.extend(y);ts.append(ms)
                    compare(m,torch.cat(post),late[idx[:64]])
                    runs[m]=dict(early=pred,late=out,order=idx.tolist(),score=p.tolist(),early_ms=dur+rankms,rank_ms=rankms,chunk_ms=ts)
                del state,data,hidden,options
            return dict(runs=runs,single=single,sequence=timeline,cache_error=maxdev,errors=mismatches,cached=late.argmax(1).tolist(),early=z0.argmax(1).tolist())
        if task=='warmup':
            warm=trial()
            warm.update(width=pilot['width'],pilot=pilot['id'],peak=torch.cuda.max_memory_allocated(),capacity=torch.cuda.get_device_properties(0).total_memory)
            print('RFR warmup',tag,warm['width'],warm['peak'],flush=True)
            continue
        records[task]=dict(ids=panel['row_ids'],width=int(batches[0][0].shape[1]),runs=[trial() for _ in range(3)])
        parts.save(tag,task,records[task],fp,store)
    save(tag+'_trajectory',dict(tag=tag,depths=[e,e+1],tasks=records,warm=warm,
        setup_ms=dict(calibration_forward=forward,setup=fitms,probe=probems,control_forward=forward0,control_setup=fitms0),calibration_count=len(trainrows)),start)
