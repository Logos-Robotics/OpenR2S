"""Deform360 pilot03 and RSI 01 numerical routines. No dataset or target access."""
import numpy as np
import torch
from scipy.spatial import cKDTree
def contact(x,poses,opening):
    # Local coordinates of the two 62 x 25 mm UMI pads in the Deform360 EEF frame.
    # Until contact, the observed initial surface is at rest. Each controller
    # may acquire its own patch, using only pose samples at or before that step.
    R,t=poses[:,:,:3,:3],poses[:,:,:3,3]
    half=np.maximum(0,.03546242-.038+(np.clip(opening,.04,.112)-.04)*.033/.072)
    weights,positions,observed=[],[],[]
    for j in range(t.shape[1]):
        u=(x[None]-t[:,j,None])@R[:,j]
        sign=np.where(u[:,:,0]>=0,1.,-1.)
        gap=np.stack([np.abs(u[:,:,0])-half[:,j,None],np.maximum(abs(u[:,:,1]-.1705)-.031,0),
                      np.maximum(abs(u[:,:,2]+.0023-.0005*sign)-.0125,0)],axis=-1)
        dist=np.linalg.norm(gap,axis=-1)
        near=np.flatnonzero(dist.min(1)<.025)
        i=int(near[0]) if len(near) else 0
        shift=np.broadcast_to(u[i],(len(t),len(x),3)).copy()
        shift[:,:,0]+=(half[:,j]-half[i,j])[:,None]*sign[i]
        tgt=shift@R[:,j].transpose(0,2,1)+t[:,j,None,:]
        release=np.exp(-np.maximum(half[:,j]-half[i,j]-.004,0.)/.006)
        if not len(near):
            release[:]=0
        release[:i]=0
        weights.append((dist[i],release))
        positions.append(tgt)
        observed.append(dict(first_contact=i if len(near) else None,min_distance_mm=float(dist.min()*1000),
                 pose_travel_mm=float(np.linalg.norm(np.ptp(t[:,j]+.17*R[:,j,:,1],axis=0))*1000)))
    return np.stack(positions,axis=1),weights,observed


def push_step(y,offset,motion):
    # Unilateral kinematic pusher, no tensile force after separation.
    center=offset[None,None,:,:]
    rel=y[:,:,None,:]-center
    norm=torch.linalg.vector_norm(rel,dim=-1,keepdim=True).clamp_min(.0001)
    normal=rel/norm
    vn=(motion[None,None]*normal).sum(-1,keepdim=True).clamp_min(0.)
    return y+(normal*vn*((.021-norm)/.010).clamp(0.,1.)).sum(2).clamp(-.008,.008)


@torch.inference_mode()
def simulate(x,poses,opening,hz,params,device,push=False):
    """Batched damped distance-constraint dynamics with compliant contact."""
    def ten(a):
        return torch.as_tensor(a,dtype=torch.float32,device=device)
    def field(key):
        return ten([p[key] for p in params])[:,None,None]
    targets,profiles,quality=contact(x,poses,opening)
    if push:
        pads=ten(poses[:,:,:3,3]+.1705*poses[:,:,:3,1])
    radii=np.asarray([p['radius'] for p in params])
    # Local constraints use normalized weights to limit effects of sampling density.
    w=np.stack([np.exp(-.5*(dist[None,None,:]/radii[None,:,None])**2)*release[:,None,None]
                for dist,release in profiles],axis=-1)
    total=w.sum(-1,keepdims=True)
    goal=ten(np.einsum("tbnh,thnc->tbnc",w/np.maximum(total,1e-12),targets))
    coupling=ten(np.clip(total,0.,1.)*.75)
    if params[0].get("contact","gaussian")=="compact":
        # Finite support Wendland kernel. Preserve the jaw release gate.
        r=np.stack([dist[None,:]/(2.5*radii[:,None]) for dist,_ in profiles],axis=-1)
        ww=np.maximum(1-r,0)**4*(1+4*r)
        w=ww[None]*np.stack([release for _,release in profiles],axis=-1)[:,None,None,:]
        total=w.sum(-1,keepdims=True)
        goal=ten(np.einsum("tbnh,thnc->tbnc",w/np.maximum(total,1e-12),targets))
        coupling=ten(np.clip(total,0,1)*.75)
    maxk=max(p["k"] for p in params)
    lengths,nbr=cKDTree(x).query(x,k=maxk+1)
    nbr=torch.as_tensor(nbr[:,1:].copy(),dtype=torch.long,device=device)
    rest=ten(lengths[:,1:].copy())[None,:,:,None]
    adj=(torch.arange(maxk,device=device)[None,None,:]<field("k"))[:,:,:,None]
    alpha=field('stiffness')
    strength=adj*alpha[:,:,None,:]/field('k')[:,:,None,:]
    damping=field("retention")
    nonlinear=params[0].get('material')=='hardening'
    sub=3
    g=ten([0.,-9.81/(hz*sub)**2,0.])
    rest_y=ten(x[:,1])[None,:]
    floor=float(np.percentile(x[:,1],1))
    q=ten(x)[None].expand(len(params),-1,-1).clone()
    v=q*0
    history=[q]
    for i in range(1,len(poses)):
        for k in range(sub):
            drive=torch.lerp(goal[i-1],goal[i],(k+1)/sub)
            # Residual gravity about the initially supported pose, to avoid
            # spurious collapse of a partially observed surface at rest.
            y=q+damping*v+g*((q[:,:,1]-rest_y)/.008).clamp(0.,1.)[:,:,None]
            if push:
                motion=(pads[i]-pads[i-1])/sub
                y=push_step(y,pads[i-1]+motion*k,motion)
            for _ in range(3):
                edge=y[:,nbr]-y[:,:,None,:]
                stretch=1.-rest/torch.linalg.vector_norm(edge,dim=-1,keepdim=True).clamp_min(1.e-6)
                if nonlinear:
                    # Strain-dependent bounded stiffness for the distance constraints.
                    stretch=stretch*(1.+.25*torch.tanh(4.*stretch)**2)
                y=y+(strength*stretch*edge).sum(2)
                if not push:
                    y=y+coupling[i]*(drive-y)
                y[:,:,1]=torch.maximum(y[:,:,1],rest_y.clamp_max(floor))
            v=y-q
            v=torch.where((y[:,:,1:2]<=floor+.0005),v*.4,v)
            q=y
        history.append(q)
    a=torch.stack(history,dim=1).cpu().numpy()
    if not np.isfinite(a).all() or np.max(np.abs(a))>5:
        raise ValueError("Unstable prediction")
    return a,quality


@torch.no_grad()
def run_soft(s,params,device):
 x,T,gap,parent=s
 if len(params)==1 and params[0]['model']=='parent':return parent[None]
 # Quasistatic local elasticity. The two jaws drive a displacement field.
 # A local rotation prior and a surface Laplacian transfer motion through weakly-observed regions.
 def ten(z):return torch.as_tensor(z,dtype=torch.float32,device=device)
 p=[v for v in params if v['model']!='parent']
 def col(k):return ten([v[k] for v in p])[:,None,None,None]
 X=ten(x);radius=col('r');decay=col('decay');opening=col('opening');reg=col('regularity')
 n=len(x);a=ten(T);tr=a[:,:,:3,3];rot=a[:,:,:3,:3]
 half=(.03546242-.038+(ten(gap).clamp(.04,.112)-.04)*.033/.072).clamp_min(0)
 rots=[];jaw=[];dist=[];weights=[]
 for j in range(T.shape[1]):
  local=(X-tr[0,j])@rot[0,j]
  delta=half[:,j]-half[0,j]
  localpad=torch.stack([local[:,0].abs()-half[0,j],(abs(local[:,1]-.1705)-.031).clamp_min(0),(abs(local[:,2]+.0023)-.0125).clamp_min(0)],-1)
  dd=torch.linalg.vector_norm(localpad,dim=-1)
  dist.append(dd)
  rots.append(local@rot[:,j].transpose(1,2)+tr[:,j,None]-X)
  jaw.append(delta[:,None,None]*torch.tanh(local[None,:,0:1]/.005)*rot[:,j,None,:,0])
  weights.append(torch.exp(-(delta-.006).clamp_min(0)/.009)*float(dd.min()<.03))
 # integral of an exponentially decaying elastic response with a soft table clamp
 dst=torch.stack(dist,0); weight=torch.stack(weights,1)
 response=torch.exp(-dst[None,None]/radius)
 coef=response*weight[None,:,:,None]
 coef=coef/coef.sum(2,keepdim=True).clamp_min(1e-8)
 motion=torch.stack(rots,1); closing=torch.stack(jaw,1)
 field=torch.einsum('bfgn,fgnc->bfnc',coef,motion)+opening*torch.einsum('bfgn,fgnc->bfnc',coef,closing)
 near=dst.amin(0)
 carry=torch.exp(-decay*(near-.004).clamp_min(0)[None,None,:,None]/radius)
 follow=torch.amax(weight,1)[None,:,None,None]
 displacement=field*carry*follow
 # Smooth local discontinuities with a graph heat kernel. Blend back the prescribed surface motion at contacts.
 dist2=torch.cdist(X,X)
 length=dist2.topk(9,largest=False).values[:,-1:].clamp_min(.001)
 K=torch.softmax(-1.6*(dist2/length)**2,1)
 for _ in range(3):
  smooth=torch.matmul(K,displacement)
  displacement=displacement+reg*(smooth-displacement)
 y=X+displacement
 floor=float(np.percentile(x[:,1],1))
 y[...,1]=torch.maximum(y[...,1],X[:,1].clamp_max(floor))
 y[:,0]=X
 res=y.cpu().numpy()
 return np.concatenate([parent[None],res]) if params[0]['model']=='parent' else res
