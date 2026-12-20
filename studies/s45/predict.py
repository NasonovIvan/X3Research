"""One-cycle utility from an option-level change hazard and a conditional winner model."""
import numpy as np
from direction import priority_from_aligned
import torch

METHODS=('margin','entropy','kl','direction','switch','signed','hazard')
def signals(z,old):
    idx=z.argsort(dim=1,descending=True,stable=True)
    leader=idx[:,:1]
    gap=z.gather(1,leader)-z.gather(1,idx[:,1:])
    prev=old.gather(1,leader)-old.gather(1,idx[:,1:])
    velocity=prev-gap
    def wide(v):return v.expand_as(gap)
    p=z.softmax(1)
    win=p.gather(1,leader)
    runner=p.gather(1,idx[:,1:])
    dv=(z-old)
    # Subtract a shared directional drift estimated on the current unlabeled panel.
    rel=z-z.mean(0)
    adjusted=rel.gather(1,leader)-rel.gather(1,idx[:,1:])
    drift=dv.mean(0).expand_as(z)
    common=drift.gather(1,idx[:,1:])-drift.gather(1,leader)
    competitor_rank=torch.arange(1,z.size(1),device=z.device).float().expand_as(gap)
    features=torch.stack((gap,gap.sqrt(),gap.log1p(),prev,velocity,velocity.abs(),
        (velocity-gap).clamp_min(0),velocity/(gap+.15),adjusted,common,velocity-common,
        wide(win),runner,runner*velocity,competitor_rank,wide(gap[:,:1]),
        wide(-torch.special.xlogy(p,p).sum(1,keepdim=True)),wide(dv.std(1,keepdim=True)),
        (prev<0).float(),(adjusted<0).float(),adjusted*runner,gap*velocity),dim=2)
    return idx,features.clamp(-20,20)

def fit(x,y,lam):
    coef=np.zeros(x.shape[1]);ridge=lam*np.eye(len(coef));ridge[0,0]=1e-5
    for _ in range(25):
        p=1/(1+np.exp(np.clip(-x@coef,-30,30)))
        h=x.T@((p*(1-p))[:,None]*x)+ridge
        d=np.linalg.solve(h,x.T@(p-y)+ridge@coef)
        coef-=d
        if np.max(np.abs(d))<1e-6:break
    return coef

def train(samples):
    xs=[];ys=[]
    for z,old,late,gold in samples:
        idx,x=signals(z,old)
        event=idx[:,1:]==late.argmax(1,keepdim=True)
        a=idx[:,:1]==gold[:,None];b=idx[:,1:]==gold[:,None]
        xs.append(x.flatten(0,1))
        ys.append(torch.stack([event,event&b,event&a,((b|a)&event),b,a.expand_as(b)],2).flatten(0,1))
    X=torch.cat(xs).cpu().double().numpy()
    change,fix,harm,relevant,b,a=torch.cat(ys).cpu().numpy().T
    mean=X.mean(0);sd=X.std(0).clip(.05)
    X=np.column_stack([np.ones(len(X)),((X-mean)/sd).clip(-5,5)])
    # Factor the repair risk via a conditional choice given a meaningful switch.
    # A pooled correctness model supplies a weak prior when switches are scarce.
    link=relevant.astype(float)+.08*(b|a).astype(float)
    arr=[fit(X,y.astype(float),10.) for y in [change,fix,harm,relevant]]
    coef=np.zeros(X.shape[1]);ridge=10*np.eye(len(coef));ridge[0,0]=.01
    for _ in range(20):
        p=1/(1+np.exp(np.clip(-X@coef,-30,30)))
        step=np.linalg.solve(X.T@((link*p*(1-p))[:,None]*X)+ridge,X.T@(link*(p-b))+ridge@coef)
        coef-=step
        if np.max(abs(step))<1e-6:break
    return np.array([mean,sd]),np.column_stack([*arr,coef])

def parameters(fit_result,device):
    return [torch.as_tensor(x,dtype=torch.float32,device=device) for x in fit_result]
def score(z,old,model,m):
    p=z.softmax(1)
    if m=='margin':
        top=p.topk(2).values
        return top[:,1]-top[:,0]
    if m=='entropy':return -torch.special.xlogy(p,p).sum(1)
    if m=='kl':return (p*(z.log_softmax(1)-old.log_softmax(1))).sum(1)
    if m=='direction':
        ii=z.argsort(dim=1,descending=True,stable=True)[:,:2]
        return priority_from_aligned(z.gather(1,ii),old.gather(1,ii))
    idx,x=signals(z,old)
    norm,w=model
    x=((x-norm[0])/norm[1]).clamp(-5,5)
    change,fix,harm,relevant,choice=torch.sigmoid(x@w[1:]+w[0]).unbind(2)
    if m=='switch':return change.sum(1)
    if m=='signed':return (fix-harm).sum(1)
    benefit=(relevant*choice).sum(1)
    damage=(relevant*(1-choice)).sum(1)
    if m=='hazard':return benefit-damage
    if m=='diagnostic':return torch.stack((benefit,damage,change.sum(1)),1)
    raise ValueError(m)
