"""E3. Direct delta regression. All supervised feature extraction cross-fitted by panel."""
import numpy as np
import torch
from torch.nn.functional import one_hot,pad
from predict import centered,project_fit,forecast_inputs,evidence,ridge_option

def nested_probe(samples,states,options,train):
    # Fit the probe scale by splitting the two allowed panels once more.
    x={i:evidence(options[i],states[i]) for i in train}
    y={i:centered(one_hot(samples[i][3],samples[i][0].size(1)).float()) for i in train}
    def solve(ids):
        return ridge_option(torch.cat([x[i].flatten(0,1) for i in ids]),torch.cat([y[i].flatten() for i in ids]))
    xx=[];yy=[];ww=[]
    for panel in sorted(set(i//6 for i in train)):
        inner=[i for i in train if i//6!=panel]
        assert len(inner)==6
        beta=solve(inner)
        for i in train:
            if i//6!=panel:continue
            z,_,late,gold=samples[i]
            order=z.argsort(dim=1,descending=True,stable=True)
            a=order[:,:1]==gold[:,None];b=order[:,1:]==gold[:,None];take=a|b
            v=(x[i]@beta).gather(1,order)
            xx.append((v[:,1:]-v[:,:1])[take])
            yy.append(b[take])
            ww.append((order[:,1:]==late.argmax(1,keepdim=True))[take])
    x0,t,w=(torch.cat(v).double().cpu().numpy() for v in (xx,yy,ww))
    w=w+.25;slope=0.
    for _ in range(15):
        p=1/(1+np.exp(np.clip(-slope*x0,-30,30)))
        slope-=((w*x0*(p-t)).sum()+.5*slope)/((w*x0*x0*p*(1-p)).sum()+.5)
    return solve(train)*float(np.clip(slope,0,20))

def raw(z,h,o,proj,probe):
    idx,feat=forecast_inputs(z,h,proj,False)
    v=(evidence(o,h)@probe).gather(1,idx)
    x=torch.cat([feat,(v[:,1:]-v[:,:1]).unsqueeze(-1)],-1)
    return pad(x,(0,0,0,4-x.shape[1])),pad(torch.ones_like(x[:,:,:1]),(0,0,0,4-x.shape[1]))

def design(x,mask,mu,inv):
    return torch.cat((((x-mu)*inv).clamp(-5,5)*mask,mask),2).flatten(1)

def train_gain(samples,states,options,groups):
    assert len(groups)==1728 and len(samples)==18
    xs=[];masks=[];targets=[]
    for hold in range(3):
        ii=[i for i in range(18) if i//6!=hold]
        outer=set(groups[hold*576:(hold+1)*576])
        assert outer.isdisjoint([g for j in ii for g in groups[j*96:j*96+96]])
        proj=project_fit(samples,states,ii)
        probe=nested_probe(samples,states,options,ii)
        for i in range(6*hold,6*hold+6):
            z,_,late,y=samples[i]
            x,mask=raw(z,states[i],options[i],proj,probe)
            xs.append(x);masks.append(mask)
            targets.append((late.argmax(1)==y).float()-(z.argmax(1)==y).float())
    x=torch.cat(xs).double();m=torch.cat(masks).double();y=torch.cat(targets).double()
    n=m.sum(0).clamp_min(1);mu=(x*m).sum(0)/n
    sd=(((x-mu).square()*m).sum(0)/n).sqrt()
    inv=torch.where(sd>1e-12,1/sd,torch.zeros_like(sd))
    X=design(x,m,mu,inv);bar=X.mean(0);X=X-bar
    g=X.T@X;g.diagonal().add_(.01*len(y))
    w=torch.linalg.solve(g,X.T@(y-y.mean()))
    intercept=y.mean()-bar@w
    assert all(torch.isfinite(a).all() for a in (w,intercept,mu,inv))
    return tuple(a.float() for a in (mu,inv,w,intercept)),dict(n=len(y),alpha=.01*len(y),classes=[int((y==i).sum()) for i in (-1,0,1)],available=m.sum(0).flatten().tolist())

def gain_ridge(z,h,o,proj,probe,params):
    mu,inv,w,b=params
    x,m=raw(z,h,o,proj,probe)
    return design(x,m,mu,inv)@w+b
