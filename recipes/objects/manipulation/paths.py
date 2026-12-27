from common import *
from kin import fk,HOME,inverse,limits,Rotation,TCP,ALIGN
from pour import motion,ease,classify,CX,BASE
import numpy as np
from functools import lru_cache
from math import sin,cos,pi
def rot(axis):return lambda a:Rotation.from_euler(axis,a,degrees=True).as_matrix()
rx,ry,rz=map(rot,'xyz')
down=np.array([[0.,1,0],[1,0,0],[0,0,-1]])
# Rotations on tool local X select finger separation. TCP distances in mm.
def step(t,a,b):return float(ease((t-a)/(b-a)))
def pulse(t,a,b,c,d):return step(t,a,b)-step(t,c,d)
def basepose(x,y,z,yaw):return (np.array([x,y,z],float),rz(yaw))
def cmd(base,target,rotation,half):return base,np.array(target,float),rotation,half
def top(base,target,half,across='y'):
 return cmd(base,target,(down if base[1][0,0]>-.9 else rz(180)@down) if across=='y' else rz(-90)@down,half)
def bodyarm(x,z,angle,half,xbase=-46):
 b=basepose(xbase,525,0,-90)
 return cmd(b,[x,0,z],b[1]@ALIGN@rz(-angle),half)
def matrix(v=np.zeros(3),r=np.eye(3)):
 m=np.eye(4);m[:3,:3]=r;m[:3,3]=v;return m
def screw(t):
 def f(x):return x+.8*(x>=4.88)+.8*(x>=8.04)
 def s(a,b):return step(t,f(a),f(b))
 grip=33+15*(1-s(.18,.85)+s(19.16,19.62))
 strokes=s(1.92,3.70)+s(5.08,6.86)+s(8.24,10.02)
 reset=s(3.90,4.88)+s(7.06,8.04)
 opening=1-s(1.54,1.86)+s(3.70,3.90)-s(4.88,5.08)+s(6.86,7.06)-s(8.04,8.24)
 theta=strokes*150;wrist=(strokes-reset-.5)*150
 lift=6.4*theta/360+65*s(10.02,10.79);move=s(10.78,11.97)
 cap=np.array([286*move,202*move,215+lift])
 b=basepose(375,0,252,180)
 return grip,cap,theta,cmd(b,cap+[0,0,61*(1-s(.57,1.53))],b[1]@rz(wrist)@down,16.82+12*opening)
@lru_cache(None)
def load(i):
 if i==1:
  s=np.loadtxt(old(1)/'evaluation/mujoco_state.csv',delimiter=',',skiprows=1)[::40]
  return s,np.loadtxt(out(1)/'free.csv',skiprows=1,delimiter=',')
 if i==2:return np.load(old(2)/'simulation/fit/clip6.npz')['motion']
 return np.loadtxt(old(i)/'simulation/states.csv',delimiter=',',skiprows=1)[:,2]
def spec(i,new):
 return (0,0,[0,463,649,450,480][i]) if new else [(0,0,0),(2,0,144),(6,30,151),(6,0,159),(10,0,160)][i]
def plan(i,new,j):
 t=j/30
 def s(a,b):return step(t,a,b)
 def h(a,b,c,d):return pulse(t,a,b,c,d)
 d={};arms=[]
 if i==1:
  if new:
   b=basepose(-153,345,188,-90)
   k=max(0,j-282);a=load(1)[1][k]
   xy=h(3.6,6.2,19,20);lift=131*h(2.15,3.85,6.23,7.48)+48*s(6.23,7.48)
   x=-114+16*xy;y=-143*(1-xy)
   if j>=282:x,y,lift=a[1:4]*1000
   d.update(pos=[x,y,lift],ori=Rotation.from_quat(a[[5,6,7,4]]).as_matrix(),wheel=a[11],v=a[-2])
   u=s(7.97,8.94)
   target=[(-128+16*xy)*(1-u)+(a[-1]*1000-17)*u,-143*(1-xy),
           17+131*h(2.15,3.85,6.23,7.48)+48*s(6.23,7.48)+78*(1-s(.3,1.5))+72*h(7.88,8.49,8.68,9.4)+83*s(10.93,12.8)]
   gap=43-16*h(1.55,2.1,7.51,7.86)-42*s(8.39,8.8)
   arms=[top(b,target,gap)]
   d['pad']=bool(t>=9.4)
  else:
   # Constrained wind-up before release, measured state from free-roll integration thereafter.
   a=load(1)[0][max(0,min(38,j-98))]
   x=68-100*s(1.36,2.83)+23*s(2.83,3.27)+1000*a[1]
   d.update(pos=[x,0,0],ori=np.eye(3),wheel=(x-68)/10.65,v=a[4] if 98<=j<=136 else 0)
   b=basepose(58,388,116,-90)
   u=s(3.2,3.85)
   arms=[top(b,[(x+39)*(1-u)+161*u,0,29+83*(1-s(.3,1.29))+90*s(3.05,3.72)],1)]
 elif i==2:
  if new:
   x,z,a=motion(t-13.6,.145,124)
   half,cap,theta,arm2=screw(t)
   arms=[bodyarm(1000*x,1000*z,np.rad2deg(a),half),arm2]
   d.update(pos=[x*1000,0,z*1000],angle=np.rad2deg(a),cap=cap,theta=theta,flow=max(0,min(225,j-408)))
  else:
   a=load(2)[j,2];angle=np.rad2deg(a)
   d.update(pos=[0,0,200],angle=angle,flow=j)
   arms=[bodyarm(0,200,angle,33,xbase=40)]
 elif i==3:
  b=basepose(0,358,300 if new else 157,-90)
  if new:
   # Grasp 14 mm below the upper edge, extract 102 mm of concealed material, lift and carry.
   rise=65*(1-s(.43,2.47))+188*s(3.84,9.54)
   x=-7-121*s(9.55,13.3);y=1-58*s(9.55,13.3)
   d.update(q=0.,feed=188*s(3.84,9.54),shift=[x+7,y-1],pin=[x,y,126+rise])
   arms=[top(b,d['pin'],21-20.65*s(2.72,3.63))]
  else:
   f=h(.55,1.32,1.85,2.22)+s(2.29,2.75)
   q=f if j<100 else load(3)[min(j-100,15)]* (1-s(3.86,4.18))
   d.update(q=q)
   arms=[top(b,[5,-34,65-10*f+48*(1-s(.06,.56))+81*s(3.29,4.09)],1,'x')]
 else:
  if new:
   lift=175*h(3.5,6.22,10.58,13.03)
   y=440*s(6.44,10.46)
   d.update(q=0.,pos=[0,y,15+lift],sag=lift/175)
   openA=1-h(2.25,3.29,13.15,13.83);up=84*(1-s(.27,2.15)+s(13.91,15.87))
   arms=[top(basepose(-457,92,235,0),[-82,y-128,15+lift+39+up],32+14*openA,'x'),
         top(basepose(539,220,254,180),[159,y,15+lift+74+up],28.6+15*openA)]
  else:
   q=s(1.15,2.38) if j<120 else load(4)[min(j-120,21)]
   d.update(q=q,pos=[0,0,220],sag=0.)
   # Support near the proximal bend, release the free caudal segment.
   b=basepose(103,562,0,-90)
   # Retarget a station of the bendable spine (material coordinate 121 mm).
   a=2.82743338823*(121-30)/167*s(1.15,2.38)
   px=30+91*np.sinc(a/pi);pz=147+91*np.sinc(a/(2*pi))**2*a*.5
   retract=56*(1-s(.02,.75)+s(3.94,4.71))
   arms=[cmd(b,[px,retract,pz],b[1]@ALIGN@rz(90-np.degrees(a)),48-13*h(.74,1.16,3.79,3.99))]
 return d,arms

def bake(i,new,stride=1):
 clip,start,n=spec(i,new);seeds={};rows=[];coords=[];errors=[]
 for j in range(0,n,stride):
  d,arms=plan(i,new,j)
  row=[j/30];mats=[]
  for k,(base,target,ori,gap) in enumerate(arms):
   p,r=base
   seed=seeds.get(k,(HOME+[0,0,0,0,0,pi/2]) if i==4 and not new else HOME if i==2 and k==0 else np.array([0.,1.95,-1.32,0.,1.,0.]))
   try:q=inverse(seed,r.T@(target-p)*.001,r.T@ori)
   except Exception as ex:raise RuntimeError(f'IK failed for object {i}, frame {j}, arm {k}') from ex
   q[5]=(q[5]+pi)%(2*pi)-pi
   seeds[k]=q
   Q=np.r_[q,gap*.001,-gap*.001]
   row.extend(Q)
   T=fk(Q);T[:,:3,:]=r@T[:,:3,:];T[:,:3,3]=T[:,:3,3]*1000+p
   errors.append([np.linalg.norm(T[6,:3,3]+T[6,:3,2]*135-target),np.linalg.norm(T[6,:3,:3]-ori)])
   mats.append(T)
  rows.append(row);coords.append(mats)
 a=np.array(rows);info=dict(max_fk_mm_and_rotation_matrix=np.max(errors,axis=0),n=len(a),arms=[])
 for k in range(len(mats)):
  Q=a[:,1+k*8:9+k*8];lo=Q.min(0);hi=Q.max(0);v=np.abs(np.diff(Q,axis=0)*30/stride).max(0)
  margin=np.minimum(lo-limits[0],limits[1]-hi);acc=np.abs(np.diff(Q,n=2,axis=0)*(30/stride)**2).max(0)
  ok=bool(min(margin)>-1e-7 and min(limits[2]-v)>-1e-7)
  print(i,int(new),k,ok,'m',margin[:6].round(2),'v',v[:6].round(2))
  info['arms'].append(dict(valid=ok,minimum=lo,maximum=hi,margin=margin,max_speed=v,max_acceleration=acc,limits=limits))
 if stride==1:
  name='new' if new else 'same'
  np.save(R/f'links{i}{name}.npy',np.array(coords))
  dump(out(i)/(name+'_ik.json'),info)
  tab(out(i)/(name+'_ik.csv'),['seconds']+[f'{s}_q{a+1}_'+('rad' if a<6 else 'm') for s in 'AB'[:len(mats)] for a in range(8)],rows)
if __name__=='__main__':
 for i in range(1,5):
  for new in [False,True]:bake(i,new,1)
