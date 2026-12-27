from batch import *
from mode import *
if num==3:
 # Right corner of exposed sheet relative to blue corner. Native x - 600, y - 240.
 first=100;clip=6;theta=0.
 x=[40,50,67,90,126,163,203,199,184,189,192,183,185,183,180,180]
 anchor=[224,221,218,216,215,213,211,208,208,207,205,203,202,202,201,201]
 neutral=-20.
else:
 # Apparent ventral projection. Fork centre relative to snout. Working crop 170 by 302.
 first=120;clip=10;theta=np.deg2rad(162)
 x=[96,102,104,111,118,127,143,159,182,207,230,239,230,225,224,224,224,224,224,224,224,224]
 anchor=[35,35,35,36,36,36,36,35,35,35,35,35,35,35,35,35,35,35,35,35,35,35]
 neutral=189.
scale=1 if num==3 else 720/170
obs=np.subtract(x,anchor)*scale
neutral*=scale
conf=dict(clip=clip,first=first,count=len(x),theta=theta,neutral=neutral,loaded=obs[0])
dump(S/'protocol.json',dict(**conf,target='offset in px',units='native',metric='uniform RMSE f1:end; initial omitted; neutral from final rest',grid='omega 3..24 by .5, zeta .1..1 by .05, stop 0/2/8/20/50/100. refine around best; rank RMSE then peak. Stop after two grids. No absolute acceptance threshold.',beats='must reduce RMSE and max vs constant',valid='manual outline visible, root may remain held',standalone=False))
def errs(A):
 d=A[1:]-obs[1:,None]
 return np.sqrt(np.mean(d*d,axis=0)),np.max(abs(d),axis=0)
def grid(ww,zz,kk,step):
 w,z,k=[u.ravel() for u in np.meshgrid(ww,zz,kk)]
 Q=solve(w,z,k,len(x),600,theta=theta)[:,0]
 e,h=errs(neutral+(obs[0]-neutral)*view(Q,theta))
 a=np.stack([w,z,k,e,h],axis=1);a=a[np.lexsort((h,e))]
 trials.extend([[step,*r] for r in a]);return a[0,:3]
trials=[]
w,z,k=grid(np.arange(3,24.01,.5),np.arange(.1,1.01,.05),[0,2,8,20,50,100],'coarse')
w,z,k=grid(w+np.arange(-10,11)*.05,z+np.arange(-10,11)*.005,np.unique(np.maximum(0,k+(k+1)*np.arange(-5,6)*.1)),'fine')
def score(p):
 s,y=forward(p)
 return [float(a.item()) for a in errs(y[:,None])]
p={**conf,'omega':w,'zeta':z,'stop':k}
default={**conf,'omega':10.,'zeta':.55,'stop':0}
state,y=forward(p);baseline=forward(default)[1]
energy=lambda st:.5*(st[:,1]**2+w*w*((2*(1-np.cos(theta*st[:,0]))/theta**2 if theta else st[:,0]**2)+k*np.minimum(st[:,0],0)**2))
assert np.isfinite(state).all()
flat=[a.item() for a in errs(np.full((len(x),1),obs[0]))]
tab(E/'marks.csv',['source_frame','mark_px','reference_px','offset_px','default_px','pred_px','residual_px'],[[first+i,x[i]*scale,anchor[i]*scale,obs[i],baseline[i],v,v-obs[i]] for i,v in enumerate(y)])
tab(E/'trials.csv',['grid','omega','zeta','stop','rmse','peak'],trials)
stats=dict(**p,hold=flat,default=score(default),fit=score(p),n=len(x)-1,default_params=default,unit='RMSE, peak absolute in native pixels',worst_frame=first+int(np.argmax(abs(y-obs))),ntrials=len(trials))
dump(E/'best_params.json',stats);dump(S/'mode.json',p)
check=dict(max_step_change_px=max(abs(y-forward(p,2400)[1])),zero_drift=max(abs(forward(p,load=0)[1]-neutral)),half_load_peak_px=max(abs(forward(p,load=.5)[1]-neutral)),reverse_at_end=forward(p,load=-.2)[0][-1,0],max_energy_increase=max(0.,max(np.diff(energy(state)))),initial_final_energy=energy(state)[[0,-1]],q_bounds=[min(state[:,0]),max(state[:,0])],sensitivity={str(f)+str(a):score({**p,f:p[f]*a}) for f in ['omega','zeta','stop'] for a in [.9,1.1]})
dump(E/'checks.json',check)
tab(E/'metrics_per_clip.csv',['clip','N','type','field','constant','default','fit'],[[clip,len(x)-1,'single release fit',j,flat[i],score(default)[i],score(p)[i]] for i,j in enumerate(['RMSE_px','peak_px'])])
print(stats,check)
