"""Interfold transport. One longitudinal spring-damper, unilateral coupling in the overlap, static retention at lip."""
from common import *
from pour import ease
import numpy as np
def solve(hz=1200,overlap=72,pull=1):
 # equivalent 1.4 g per sheet, 10 mm initial tab hidden, 0.03 N retaining lip force.
 dt=1/hz;mass=.0014;K=21.;C=.28;F=.03;y=v=0;rows=[]
 action=188*ease((np.arange(450)/30-3.84)/(9.54-3.84))*pull
 feed=np.interp(np.arange(15*hz)*30/hz,np.arange(450),action)
 for j,s in enumerate(feed):
  delta=np.clip(s-(102-overlap),0,overlap)
  speed=(feed[j]-feed[j-1])*.001/dt if j and 102-overlap<s<102 else 0
  tension=max(0,K*(delta*.001-y)+C*(speed-v)) if s<102 else 0
  v=max(0,v+(tension-F)*dt/mass)
  y=y+v*dt
  if j%(hz//30)==0:rows.append([j//(hz//30),j/hz,s,102-s,max(0,y*1000-5),v,tension,float(s<102)])
 return np.array(rows)
if __name__=='__main__':
 a=solve();b=solve(2400)
 tab(out(3)/'interfold.csv','frame time_s pull_mm first_remaining_mm second_visible_mm velocity_m_s coupling_N linked'.split(),a.tolist())
 dump(out(3)/'interfold.json',dict(mass_kg=.0014,overlap_mm=72,first_total_mm=186,embedded_mm=102,static_lip_N=.03,k_N_m=21,damping_Ns_m=.28,visible_mm=a[-1,4],halfstep_peak_delta_mm=np.max(abs(a[:,4]-b[:,4])),no_pull_mm=solve(pull=0)[-1,4],no_overlap_mm=solve(overlap=0)[-1,4],less_overlap_mm=solve(overlap=55)[-1,4],release_frame=int(np.where(a[:,-1]==0)[0][0])))
 print(a[-1])
