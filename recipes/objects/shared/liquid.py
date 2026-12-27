"""Estimate the fill from inverted meniscus centres. Write a new V6 sealed-case drive."""
from batch import *
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.integrate import cumulative_trapezoid
assert num==2
H=223.
# Millimetres from inner floor. Profile is an effective hydraulic section, with relief of the side ribs averaged.
profile=[[0,24],[1,27.5],[3,29.4],[7,30.9],[14,31.9],[25,32.3],[36,31.6],[50,32.25],[67,31.85],[81,32.15],[96,32.15],[110,32.1],[162,32.1],[170,32.05],[175,31.3],[181,28.6],[189,23.7],[197,18.3],[201,15.45],[205,13.15],[213,13.15]]
z=np.linspace(0,213,5001);h,r=np.array(profile).T
volume=cumulative_trapezoid(np.interp(z,h,r)**2*48*np.sin(2*np.pi/48)/2/1000,z,initial=0)
# Source 06. Front/back meniscus midpoint in native pixels, and apparent base and cap centre. No dynamic labels.
marks=np.array([[158,101,395,643],[168,80,380,625],[178,65,371,628],[188,66,372,630],[198,64,369,630],[208,68,373,630],[216,68,374,632]])
ratio=(marks[:,2]-marks[:,1])/(marks[:,3]-marks[:,1])
def run(q,nodes=5001):
 grid=np.linspace(0,213,nodes)
 vol=cumulative_trapezoid(np.interp(grid,h,r)**2*48*np.sin(2*np.pi/48)/2/1000,grid,initial=0)
 wall=ratio/(ratio+q*(1-ratio))*H-5
 return 1-np.interp(wall,grid,vol)/vol[-1]
targets=run(1.16)
trials=[]
for x in np.arange(200,601)*.001:
 pred=(np.interp((1-x)*volume[-1],volume,z)+5)/H
 err=pred*1.16/(1+pred*.16)-ratio
 trials.append((x,float(np.mean(abs(err))),max(abs(err))))
fill,mae,peak=min(trials,key=lambda x:x[1]);tab(E/'trials.csv',['fill','mean_abs_proj_height','max_abs_proj_height'],trials)
tab(E/'gauges.csv',['frame','base_px','surface_px','cap_px','fitted_per_frame'],np.c_[marks,targets])
best=dict(fill=fill,inner_ml=volume[-1],water_ml=volume[-1]*fill,level_mm=5+np.interp(fill*volume[-1],volume,z),eye_scale_ratio=1.16,mae=mae,worst=peak,default_mae=trials[300][1],fill_sensitivity=[np.median(run(v)) for v in [1.05,1.27]],grid_change=float(max(abs(run(1.16)-run(1.16,10001)))),n=7)
dump(E/'best_params.json',best);print(best)
tab(E/'metrics_per_clip.csv',['clip','field','N','base','after','type'],[[6,'fraction of projected bottle height MAE',7,best['default_mae'],mae,'fit']])
# Times are measured, inclination is an apparent in-plane angle. Translation not calibrated: prescribe fixed pivot.
key=np.array([[30,0],[36,0],[42,18],[48,38],[54,58],[60,72],[66,87],[72,103],[78,122],[84,137],[90,152],[96,170],[102,180],[114,180],[140,180],[180,180]])
tab(E/'drive_keys.csv',['source_frame','tilt_deg'],key)
ang=PchipInterpolator(key[:,0],key[:,1])(np.arange(30,181))
vessel=dict(profile_mm=profile,sides=48,capacity_ml=None,pivot_mm=111.5,base_mm=5,height_mm=223)
for name,k in [('pilot',5),('flip',len(ang))]:
 folder=S/name;folder.mkdir(exist_ok=True)
 case=dict(schema='v6.fluid/1',vessel=vessel,motion='motion.csv',motion_scale='metric',split=dict(model=[],fit=[6],holdout=[]),hz=1200,settle_s=.22,rho=998,sigma=.072,variants={key:dict(fill=value,mu=.0008,box=dims) for key,value,dims in [('fit',fill,[10,10,14]),('half',.5,[10,10,16])]})
 dump(folder/'case.json',case)
 with (folder/'motion.csv').open('w',newline='') as f:
  a=csv.writer(f);a.writerow(['clip','time_s','x_m','z_m','theta_rad'])
  for i,x in enumerate(ang[:k]):a.writerow([6,i/30,0,0,np.deg2rad(x)])
