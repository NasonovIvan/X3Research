from conditional import evaluate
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

# Forecast the innovation of the next cycle, using only the currently available state.
METHODS=METHODS+('static_pair','forecast','instability','paired')
def centered(x):
    return x-x.mean(1,keepdim=True)

def project_fit(samples,states,ids):
    # Multi-response kernel ridge. No task labels or future hidden states as features.
    def pad(x):return torch.nn.functional.pad(centered(x),(0,5-x.size(1)))
    vs=[states[i] for i in ids]
    targets=[]
    for i in ids:
        z,_,late,y=samples[i]
        onehot=torch.nn.functional.one_hot(y,z.size(1)).float()
        targets.append(torch.cat((pad(late-z),pad(onehot-z.softmax(1))),1))
    x=torch.cat(vs).float()
    y=torch.cat(targets)
    h=x.mean(0)
    x=x-h
    scale=x.square().sum(1).mean().sqrt().clamp_min(.001)
    x=x/scale
    y0=y.mean(0)
    a=torch.linalg.solve(x@x.T+torch.eye(len(x),device=x.device)*.4,y-y0)
    weight=(x.T@a)/scale
    return weight,y0-h@weight

def forecast_inputs(z,h,projection,static):
    k=z.size(1)
    if static:
        dz=torch.zeros_like(z)
        correction=dz
    else:
        w,b=projection
        x=h.float()@w+b
        dz=centered(x[:,:k])
        correction=centered(x[:,5:5+k])
    q=z.softmax(1)
    idx=z.argsort(dim=1,descending=True,stable=True)
    def gap(x):
        a=x.gather(1,idx)
        return a[:,:1]-a[:,1:]
    g=gap(z)
    next_gap=g+gap(dz)
    unbias=gap(z-z.mean(0))
    prob=gap(q)
    relative=gap(q-q.mean(0))
    evol=gap(dz)
    winner=q.gather(1,idx[:,:1]).expand_as(g)
    rank=torch.arange(1,k,device=z.device).float().expand_as(g)
    vec=[g,g.sqrt(),g.log1p(),unbias,relative,prob,winner,winner-prob,rank,
         g[:,:1].expand_as(g), (unbias<0).float(),unbias.abs()]
    if not static:
        vec.extend([next_gap,next_gap.abs(),(next_gap<0).float(),evol,evol.abs(),evol/(.2+g),
                    gap(correction),prob+gap(correction),gap(dz-dz.mean(0))])
    return idx,torch.stack(vec,dim=2).clamp(-25,25)

def estimate(samples,states,static=False):
    # Exclude an entire calibration panel (both graph variants) to learn the meta-model.
    n=len(samples)
    assert n==18
    xs=[];ys=[]
    for j in range(3):
        proj=None if static else project_fit(samples,states,[i for i in range(n) if i//6!=j])
        for i in range(j*6,(j+1)*6):
            z,_,late,gold=samples[i]
            idx,features=forecast_inputs(z,states[i],proj,static)
            a=idx[:,:1]==gold[:,None];b=idx[:,1:]==gold[:,None]
            cross=idx[:,1:]==late.argmax(1,keepdim=True)
            xs.append(features.flatten(0,1))
            ys.append(torch.stack([cross&(a|b),a.expand_as(b),b],2).flatten(0,1))
    x=torch.cat(xs).double().cpu().numpy()
    change,a,b=torch.cat(ys).cpu().numpy().T
    mean=x.mean(0);sd=x.std(0).clip(.05)
    X=np.column_stack([np.ones(len(x)),((x-mean)/sd).clip(-5,5)])
    occur=fit(X,change.astype(float),20.)
    # Learn direction on meaningful changes, shrinking to pairwise correctness on all data.
    link=change.astype(float)+.2*(b|a).astype(float)
    coef=np.zeros(X.shape[1]);ridge=25*np.eye(len(coef));ridge[0,0]=2.
    for _ in range(22):
        p=1/(1+np.exp(np.clip(-X@coef,-30,30)))
        step=np.linalg.solve(X.T@((link*p*(1-p))[:,None]*X)+ridge,X.T@(link*(p-b))+ridge@coef)
        coef-=step
        if np.max(abs(step))<1e-6:break
    return parameters((np.array([mean,sd]),np.column_stack([occur,coef])),states[0].device)

def setup(samples,states):
    from pathlib import Path
    import json
    coefficients=torch.tensor(json.loads(Path(__file__).with_name('coef.json').read_text())['coef'],dtype=torch.float32,device=states[0].device)
    return (coefficients,parameters(train(samples),states[0].device),project_fit(samples,states,range(len(samples))),
            estimate(samples,states),estimate(samples,states,True))

def predict(z,old,h,weights,method):
    coefficients,legacy,proj,forecast,ablate=weights
    if method not in ('static_pair','forecast','record','paired','instability','conditional'):
        return score(z,old,legacy,method)
    static=method=='static_pair'
    _,feat=forecast_inputs(z,h,proj,static)
    norm,w=ablate if static else forecast
    event,sign=torch.sigmoid(((feat-norm[0])/norm[1]).clamp(-5,5)@w[1:]+w[0]).unbind(2)
    fix=(event*sign).sum(1);harm=(event*(1-sign)).sum(1)
    if method=='instability':return fix+harm
    if method in ('paired','record','conditional'):
        margin=score(z,None,legacy,'margin')
        entropy=score(z,None,legacy,'entropy')
        fix,harm,conditional=evaluate(margin,entropy,fix,harm,coefficients)
        if method=='conditional':return conditional
        if method=='record':return torch.stack((fix,harm,event.sum(1)),1)
    return fix-harm

# S50: learn which candidate is supported by its text, rather than only by its letter.
METHODS=METHODS+('text_only','content')
def evidence(o,h):
    # Remove common question and average position components, without labels.
    x=o.float()
    x=x-x.mean(1,keepdim=True)
    x=x-x.mean(0,keepdim=True)
    q=h.float()
    q=q-q.mean(0,keepdim=True)
    q=q/q.square().mean(1,keepdim=True).clamp_min(1e-8).sqrt()
    return torch.nn.functional.normalize(torch.cat((x,x*q[:,None].clamp(-4,4)),2),dim=2)

def ridge_option(X,y):
    # A single linear answer probe across all option positions and all tasks per model.
    if X.shape[1]<X.shape[0]:
        g=X.T@X
        g.diagonal().add_(1.)
        return torch.linalg.solve(g,X.T@y)
    g=X@X.T
    g.diagonal().add_(1.)
    return X.T@torch.linalg.solve(g,y)

def calibrate_text(samples,states,options):
    features=[evidence(o,h) for o,h in zip(options,states)]
    ys=[centered(torch.nn.functional.one_hot(y,z.size(1)).float()) for z,old,late,y in samples]
    def solve(ids):
        x=torch.cat([features[i].flatten(0,1) for i in ids])
        y=torch.cat([ys[i].flatten() for i in ids])
        return ridge_option(x,y)
    contrasts=[];changes=[];labels=[]
    for f in range(3):
        beta=solve([i for i in range(18) if i//6!=f])
        for i in range(f*6,f*6+6):
            z,_,late,y=samples[i]
            p=features[i]@beta
            idx=z.argsort(dim=1,descending=True,stable=True)
            a=idx[:,:1]==y[:,None];b=idx[:,1:]==y[:,None]
            take=a|b
            contrasts.append((p.gather(1,idx[:,1:])-p.gather(1,idx[:,:1]))[take])
            changes.append((idx[:,1:]==late.argmax(1,keepdim=True))[take])
            labels.append(b[take])
    x=torch.cat(contrasts).double().cpu().numpy()
    y=torch.cat(labels).double().cpu().numpy()
    w=.25+torch.cat(changes).double().cpu().numpy()
    slope=0.
    for _ in range(15):
        p=1/(1+np.exp(np.clip(-slope*x,-30,30)))
        slope-=((w*x*(p-y)).sum()+.5*slope)/((w*x*x*p*(1-p)).sum()+.5)
    return solve(range(18))*float(np.clip(slope,0,20))

def route(z,old,h,o,weights,m):
    base,probe=weights
    if m not in ('content','text_only','readout','sign','probe'):
        return predict(z,old,h,base,m)
    values=evidence(o,h)@probe
    idx,feat=forecast_inputs(z,h,base[2],False)
    norm,w=base[3]
    crossing,sign=(((feat-norm[0])/norm[1]).clamp(-5,5)@w[1:]+w[0]).unbind(2)
    event=torch.sigmoid(crossing)
    p=values.gather(1,idx)
    evidence_gap=p[:,1:]-p[:,:1]
    win=torch.sigmoid(evidence_gap if m in ('text_only','probe') else sign+evidence_gap)
    fix=(event*win).sum(1)
    harm=(event*(1-win)).sum(1)
    if m=='readout':return torch.stack((fix,harm,event.sum(1)),1)
    if m in ('sign','probe'):return fix/(fix+harm).clamp_min(1e-12)
    return fix-harm

# S52 negative control retains letter position but breaks question alignment.
_s50_route=route
METHODS=METHODS+('placebo',)
def route(z,old,h,o,weights,m):
    if m in ('placebo','shuffle_sign'):
        return _s50_route(z,old,h,o.roll(1,0),weights,'content' if m=='placebo' else 'sign')
    return _s50_route(z,old,h,o,weights,m)

# S54. Estimate the direction on held-out task families during calibration.
legacy_route=route
METHODS=('margin','entropy','forecast','instability','paired','content','text_only','static','placebo54','transfer')
def gap_features(z,p,v):
    def normalized(x):
        a=centered(x.float())
        a=a-a.mean(0,keepdim=True)
        return a/(a.square().mean().sqrt().clamp_min(.0001))
    idx=z.argsort(dim=1,descending=True,stable=True)
    def gap(x):
        y=x.gather(1,idx)
        return y[:,1:]-y[:,:1]
    return torch.stack([gap(normalized(p)),gap(normalized(v)),gap(normalized(z)),gap(z).clamp(-5,5)],2).clamp(-6,6)
def calibrate_transfer(samples,states,options,previous):
    assert len(samples)==18
    groups=[0,1,0,2,3,4]*3 # chain and cycle share a world
    targets=[centered(torch.nn.functional.one_hot(y,z.size(1)).float()) for z,old,late,y in samples]
    def crossfit(xs):
        # Use the same candidate regression without test-time labels.
        def solve(ids):
            return ridge_option(torch.cat([xs[i].flatten(0,1) for i in ids]),torch.cat([targets[i].flatten() for i in ids]))
        preds=[None]*18
        for g in range(5):
            beta=solve([j for j in range(18) if groups[j]!=g])
            for i in range(18):
                if groups[i]==g:preds[i]=xs[i]@beta
        return preds,solve(range(18))
    p,static_beta=crossfit([evidence(o,h) for o,h in zip(options,states)])
    v,velocity=crossfit([evidence(o.float()-b.float(),h) for o,b,h in zip(options,previous,states)])
    X=[];Y=[];W=[]
    for i,(z,old,late,gold) in enumerate(samples):
        idx=z.argsort(dim=1,descending=True,stable=True)
        a=idx[:,:1]==gold[:,None];b=idx[:,1:]==gold[:,None]
        relevant=a|b
        flip=idx[:,1:]==late.argmax(1,keepdim=True)
        X.append(gap_features(z,p[i],v[i])[relevant]);Y.append(b[relevant])
        w=.25+flip[relevant].float()
        W.append(96*w/w.sum())
    x=torch.cat(X).cpu().double().numpy()
    y=torch.cat(Y).cpu().double().numpy();w=torch.cat(W).cpu().double().numpy()
    def solve(x):
        coef=np.zeros(4);penalty=35*np.eye(4)
        for _ in range(18):
            prob=1/(1+np.exp(np.clip(-x@coef,-30,30)))
            coef-=np.linalg.solve(x.T@((w*prob*(1-prob))[:,None]*x)+penalty,x.T@(w*(prob-y))+penalty@coef)
        return torch.as_tensor(coef,device=states[0].device,dtype=torch.float32)
    return velocity,solve(x),solve(x*np.array([1.,0.,1.,1.])),static_beta
def route(z,old,h,o,weights,m):
    base,probe,adjust=weights
    if m not in ('transfer','static','placebo54','new_sign','static_sign','broken_sign','new_record'):
        return legacy_route(z,old,h,o[:,:,1] if o is not None and o.ndim==4 else o,(base,probe),m)
    velocity,w,ablation,static_beta=adjust
    idx,feat=forecast_inputs(z,h,base[2],False)
    norm,coefs=base[3]
    crossing=(((feat-norm[0])/norm[1]).clamp(-5,5)@coefs[1:,0]+coefs[0,0]).sigmoid()
    if m in ('placebo54','broken_sign'):o=o.roll(1,0)
    if m in ('static','static_sign'):
        p=evidence(o,h)@static_beta
        features=gap_features(z,p,torch.zeros_like(p))
        sign=features@ablation
    else:
        p=evidence(o[:,:,1],h)@static_beta
        v=evidence(o[:,:,1].float()-o[:,:,0].float(),h)@velocity
        sign=gap_features(z,p,v)@w
    fix=(crossing*sign.sigmoid()).sum(1)
    mass=crossing.sum(1)
    if m=='new_record':return torch.stack((fix,mass-fix,mass),1)
    if m.endswith('_sign'):return fix/mass.clamp_min(1e-12)
    return 2*fix-mass
