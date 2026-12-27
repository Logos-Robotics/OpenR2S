"""CUDA interaction workers. Read only the numeric request and initial/drive arrays."""
import json
import os
from pathlib import Path
import numpy as np

def legacy(c,s):
    import torch
    from legacy_surface import simulate,run_soft
    p=c["profile"]
    rot=np.array([[1,0,0],[0,0,-1],[0,1,0]],float)
    x=(s["x"]@rot).astype('f')
    T=s["poses"].copy()
    T[...,:3,:]=rot.T@T[...,:3,:]
    gap=s["openings"]
    if c["action"]=="push" and c["body"]=="strand" and p['push']=="rod":
        from legacy_rod import predict
        v,_=predict(x,T,gap)
        return v@rot.T,dict(solver="RSI 01 planar rod",device="cpu",steps=8*(len(T)-1),version="rod7")
    if torch.cuda.device_count()!=1:raise RuntimeError("Expected one CUDA device")
    v=simulate(x,T,gap,c['hz'],[p],"cuda:0",c["action"]=="push")[0][0]
    if p['blend']>0 and c["action"]=="grasp":
        other=run_soft((x,T,gap,v),[dict(p,model="elastic")],"cuda:0")[0]
        v=v+p['blend']*(other-v)
    torch.cuda.synchronize()
    return v@rot.T,dict(solver="OpenR2S distance constraints",version=torch.__version__,device="cuda:0",gpu=torch.cuda.get_device_name(),steps=3*(len(T)-1))

def fields(c,s):
    # Discretize independently of scoring points. Preserve identities at output.
    p=c["profile"]
    x=s["x"]
    n=min(len(x),p["samples"])
    indices=[0]
    dist=np.full(len(x),np.inf)
    for _ in range(n-1):
        dist=np.minimum(dist,((x-x[indices[-1]])**2).sum(-1))
        dist[indices]=-1
        indices.append(int(dist.argmax()))
    if n==len(x):indices=np.arange(n)
    q=x[indices]
    D=np.linalg.norm(x[:,None]-q[None],axis=-1)
    weights=1./(D**2+1e-10)
    weights/=weights.sum(1,keepdims=True)
    k=min(p["k"],n-1)
    nbr=D[indices].argsort(1)[:,1:k+1].copy()
    rest=np.linalg.norm(q[nbr]-q[:,None],axis=-1)
    # Motion of the initially contacted oriented pads, opening-dependent release.
    T=s["poses"]
    r=np.repeat(T[...,:3,:3],2,axis=1)
    centers=s["centers"]
    local=(q[None]-centers[0,:,None])@r[0]
    d=np.linalg.norm(np.maximum(np.abs(local)-s["pad"],0),axis=-1)/p["radius"]
    a=np.exp(-.5*d**2) if p["contact"]=="gaussian" else np.maximum(1-d/2.5,0)**4*(1+4*d/2.5)
    w=a[None]*np.repeat(np.exp(-np.maximum(s["half"]-s["half"][0]-.004,0)/.006),2,axis=1)[:,:,None]
    targets=local[None]@r.swapaxes(-2,-1)+centers[:,:,None]
    strength=w.sum(1)
    drive=(w[...,None]*targets).sum(1)/np.maximum(strength[...,None],1e-10)
    grip=np.minimum(strength,1.)*p["grip"]
    if c["action"]=="push":grip[:]=0
    floor=np.minimum(q[:,2],c['floor'])
    return q,weights,nbr.astype('i'),rest,drive,grip,floor

def simulate(c,s):
    p=c["profile"]
    q,W,adj,rest,drive,grip,floor=fields(c,s)
    n=len(q)
    sub=4
    h=1./(sub*c["hz"])
    name=c["engine"]
    if name=="taichi":
        from ti_drive import Solver
    else:
        from wp_drive import Solver
    runner=Solver(name,q,adj,rest,floor,p,h)
    hist=[s['x']]
    for t in range(1,len(drive)):
        for j in range(sub):
            u=(j+1.)/sub
            goal=drive[t-1]+u*(drive[t]-drive[t-1])
            pads=s["centers"][t]-s["centers"][t-1]
            runner.step(goal,grip[t],s["centers"][t-1]+u*pads,pads/sub,c["action"]=="push")
        current=runner.points()
        hist.append(s["x"]+W@(current-q))
    return np.array(hist),dict(solver=runner.label,device="cuda:0",steps=sub*(len(drive)-1),version=runner.version,nodes=n,neighbors=adj.shape[1])

def main():
    c=json.loads(Path("request.json").read_text())
    with np.load("initial.npz",allow_pickle=False) as f:s=dict(f)
    y,info=(legacy if c["engine"]=="rsi" else simulate)(c,s)
    y[0]=s["x"]
    info.update(engine=c["engine"],visible_gpu=os.environ["CUDA_VISIBLE_DEVICES"])
    np.savez_compressed("prediction.npz",xyz=y,ids=s["ids"],frames=s["frames"])
    Path("engine.json").write_text(json.dumps(info))
if __name__=="__main__":main()
