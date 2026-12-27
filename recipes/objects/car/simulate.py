"""No video inputs. Drive two rear wheel hinges with torque, record true MuJoCo ground contacts."""
from media import *

import mujoco as mj
from dynamics import rollout
best=read(D/'evaluation/best_params.json')
cfg=read(ME/'design.json')
def simulate(power=1.,direction=1,step_hz=1200,stationary=False):
 model=mj.MjModel.from_xml_path(str(D/'simulation/rx7.xml'))
 model.opt.timestep=1/step_hz
 d=mj.MjData(model)
 r=cfg['tire_radius_mm']*.001;start_speed=0. if stationary else best['initial_speed_m_s']
 dofs=[model.joint(n+'_spin').dofadr[0] for n in ['Wheel_FL','Wheel_FR','Wheel_RL','Wheel_RR']]
 assert len(set(dofs))==4
 # Wheel inertia is coupled through friction. Use effective mass only to convert estimated acceleration to a torque.
 meff=sum(model.body_mass)+4*3.5e-7/r**2
 for _ in range(step_hz//3):mj.mj_step(model,d)
 d.qvel[:]=0.;x0=d.qpos[:3].copy();d.qvel[0]=direction*start_speed;d.qvel[dofs]=direction*start_speed/r
 count=[];pen=[];states=[];slip=[];torques=[];states_q=[]
 for i in range(round(best['duration_s']*step_hz)+1):
  x,y,z=d.qpos[:3]-x0
  a=max(0.,best['net_a0_m_s2']*power-best['net_k_s2']*direction*x)
  # Coupled Newton-Euler integration, without commanded car poses or future observations
  tau=direction*.5*meff*a*r;d.qfrc_applied[dofs[2:]]=tau
  mj.mj_forward(model,d)
  contacts=[(model.geom(u.geom1).name,model.geom(u.geom2).name,u.dist) for u in d.contact]
  wheels=set(v for pair in contacts if 'wood' in pair for v in pair[:2] if '_tire' in v)
  count.append(len(wheels));pen.append(max([0.]+[-p[2] for p in contacts]))
  states_q.append(d.qpos.copy());slip.append(max(abs(d.qvel[dofs]*r-d.qvel[0])))
  states.append([i/step_hz,x,y,z,d.qvel[0],tau,len(wheels),pen[-1],slip[-1],*d.qpos])
  mj.mj_step(model,d)
 out=np.array(states)
 assert np.isfinite(out).all()
 return out,dict(hz=step_hz,mass_kg=float(sum(model.body_mass)),steps=len(out)-1,travel_m=x,max_lateral_m=float(max(abs(out[:,2]))),max_z_delta_m=float(max(abs(out[:,3]))),four_contact_fraction=count.count(4)/len(count),wheel_min=min(count),penetration_m=max(pen),peak_slip_m_s=max(slip),max_hinge_rad=max(abs(out[:,16:19]).ravel()))
if __name__=='__main__':
 checks={'mujoco':mj.mj_versionString()}
 states,checks['nominal']=simulate()
 refined,checks['refined']=simulate(step_hz=2400)
 for name,kw in [('rest',dict(power=0,stationary=True)),('coast',dict(power=0)),('reversed',dict(direction=-1)),('lower',dict(power=.75))]:
  _,checks[name]=simulate(**kw)
 checks['convergence_max_m']=max(abs(refined[::2,1]-states[:,1]))
 r=D/'evaluation'
 np.savetxt(r/'mujoco_state.csv',states,delimiter=',',header='time_s,x_m,y_m,z_shift_m,v_m_s,each_rear_torque_Nm,wheels_touching,max_depth_m,peak_slip_m_s,world_x,world_y,world_z,qw,qx,qy,qz,hatch,left_lamp,right_lamp,fl,fr,rl,rr',comments='')
 # The simulation is now complete. Only the evaluation step may read the comparison table.
 comp=np.loadtxt(r/'comparison.csv',delimiter=',',skiprows=1)
 wb=best['estimated_wheelbase_m'];err=states[::40,1]/wb-comp[:,2]
 checks['rmse_wb']=float(np.sqrt(np.mean(err[1:]**2)))
 checks['rmse_proj_px']=checks['rmse_wb']*best['rim_axis_px']
 checks['max_reduced_delta_m']=float(max(abs(states[::40,1]-comp[:,5]*wb)))
 dump(r/'mj_checks.json',checks);print(json.dumps(checks,indent=1))
