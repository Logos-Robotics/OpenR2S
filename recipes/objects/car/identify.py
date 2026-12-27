"""Fit and audit the effective longitudinal model. No fitting in the simulation API."""
import math
from media import *
from dynamics import rollout
from scipy.optimize import least_squares
p=read(ME/'protocol.json');c=read(ME/'design.json')
e=D/'evaluation';w=c['wheelbase_mm']*.001
data=np.loadtxt(e/'rim.csv',skiprows=1,delimiter=',')
i=p['initial_frame'];end=p['last_free_frame'];dur=(end-i)/30
sel=(data[:,0]>=i)&(data[:,0]<=end);t=(data[sel,0]-i)/30
def velocity(col,start):
 m=(data[:,0]>=start)&(data[:,0]<=i)
 return float(np.polyfit((data[m,0]-i)/30,data[m,col]*w,2)[1])
def run(base,a,k,h=1200):
 return np.array(rollout(base,a,k,dur,h))[::h//30]
def score(pred,obs):return np.sqrt(np.mean((pred[1:]-obs[1:])**2))
def fit(col,start,trace=None):
 v0=velocity(col,start);obs=data[sel,col]*w
 def residual(z):
  a,k=z;f=run(v0,a,k)[:,1];err=score(f,obs)
  if trace is not None:trace.append([len(trace),a,k,err/w,err*1e3])
  return (f-obs)[1:]*1000
 seeds=[(a,k) for a in np.linspace(0,.4,9) for k in np.linspace(0,1.2,9)]
 z=min(seeds,key=lambda z:np.linalg.norm(residual(z)))
 opt=least_squares(residual,z,bounds=([0,0],[.4,1.2]),max_nfev=25)
 const=np.clip(np.sum(.5*t**2*(obs-v0*t))/np.sum((.5*t**2)**2),0,.4)
 return v0,obs,const,opt.x
if __name__=='__main__':
 trials=[];v0,obs,const,(a,k)=fit(13,p['velocity_fit_start'],trials)
 wb_px=math.hypot(234,37)
 results={}
 for name,(a1,k1) in dict(coast=(0,0),passive=(-p['passive_rolling_deceleration'],0),default=(p['default_a0_m_s2'],p['default_k_s2']),constant_fit=(const,0),decreasing_fit=(a,k)).items():
  pred=run(v0,a1,k1);res=pred[:,1]-obs
  results[name]=dict(clip=2,model=name,a0=a1,k=k1,n=38,valid=38,rmse_wb=score(pred[:,1],obs)/w,rmse_proj_px=score(pred[:,1],obs)/w*wb_px,approx_rmse_mm=score(pred[:,1],obs)*1000,peak_wb=max(abs(res))/w,worst_frame=int(i+abs(res).argmax()))
  print(name,results[name])
 assert len(trials)<=p['trial_budget']
 if results['constant_fit']['rmse_proj_px']-results['decreasing_fit']['rmse_proj_px']<1:a,k=const,0.
 best=dict(version='FD-04',algorithm='net traction / effective inertia, clipped linear law',initial_frame=i,terminal_frame=end,duration_s=dur,initial_speed_m_s=v0,net_a0_m_s2=a,net_k_s2=k,estimated_wheelbase_m=w,rim_axis_px=wb_px,hz=1200,scope='one fit run, projected wheelbase, no independent holdout')
 dump(e/'best_params.json',best)
 for name,head,rows in [('trials',('trial','a0','k','rmse_wb','approx_rmse_mm'),trials),('metrics_per_clip',list(results['coast']),[list(x.values()) for x in results.values()])]:
  with (e/(name+'.csv')).open('w',newline='') as f:
   wr=csv.writer(f);wr.writerow(head);wr.writerows(rows)
 states=np.array(rollout(v0,a,k,dur));sp=states[::40]
 np.savetxt(e/'rollout.csv',states,delimiter=',',header='t_s,x_m,v_mps,a_mps2',comments='')
 np.savetxt(e/'comparison.csv',np.c_[data[sel,0],t,obs/w,run(v0,0,0)[:,1]/w,run(v0,.1,.25)[:,1]/w,sp[:,1]/w],delimiter=',',header='frame,time_s,observed_wb,coast_wb,default_wb,fit_wb',comments='')
 alt=[]
 for col,start in [(13,93),(13,95),(14,94)]:
  init,y,aa,(q,b)=fit(col,start)
  alt.append(dict(column=col,history=start,v0=init,travel_wb=y[-1]/w,a0=q,k=b,rmse_wb=score(y,run(init,q,b)[:,1])/w))
 check=dict(initial_speed=v0,observed_travel_wb=obs[-1]/w,estimated_travel_m=sp[-1,1],terminal_speed=sp[-1,2],halfstep_max_diff_m=max(abs(run(v0,a,k,2400)[:,1]-sp[:,1])),alternative=alt,table_median_residual_px=np.median(data[sel,8]),table_min_inliers=int(min(data[sel,7])),zero_state_max=np.abs(run(0,0,0)[:,1]).max(),reverse_error=max(abs(np.array(rollout(v0,a,k,dur,direction=-1))[:,1]+states[:,1])),weaker_drive_end_m=run(v0,a*.75,k)[-1,1],future_blind_replay=bool(np.array_equal(sp,run(v0,a,k))))
 print(best,check);dump(e/'motion_checks.json',check)
