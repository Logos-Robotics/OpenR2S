"""New workcell. Hand release onto a level launch pad then contact-driven downhill travel. SI."""
from common import *
import numpy as np
from xml.etree import ElementTree as ET

import mujoco as mj,shutil
def smooth(u):
 u=np.clip(u,0.,1.);return u**3*(10+u*(-15+6*u))
def pusher(t):
 return -.205+.114*smooth(t/1.62)-.06*smooth((t-1.62)/1.12)
def scene(drop):
 dst=out(1)/'slope';dst.mkdir(exist_ok=True)
 src=old(1)/'simulation';shutil.copytree(src/'mesh',dst/'mesh',dirs_exist_ok=True)
 xml=ET.parse(src/'rx7.xml');w=xml.find('worldbody')
 w.find('body').set('pos',f'-.098 0 {drop}')
 def box(name,p,s,yangle=0,parent=w):
  g=ET.SubElement(parent,'geom',type='box',name=name,pos=' '.join(map(str,p)),size=' '.join(map(str,s)),euler=f'0 {yangle} 0',friction='.8 .001 .00001',solref='.0025 1',solimp='.97 .99 .0002',rgba='.35 .45 .5 1')
  return g
 box('deck',[-.115,0,drop/2],[.115,.089,drop/2])
 theta=math.atan2(drop,.414)
 box('runway',[.207-.006*math.sin(theta),0,drop/2-.006*math.cos(theta)],[math.hypot(.414,drop)/2,.089,.006],theta)
 mat=box("felt",[.534,0,-.004],[.12,.09,.0041]);mat.set("condim","6");mat.set("friction",".85 .001 .00048");mat.set("priority","1")
 box('endstop',[.655,0,.026],[.015,.09,.026]).set('solref','.004 1.25')
 push=ET.SubElement(w,'body',mocap='true',name='pusher',pos=f'-.205 0 {drop+.013}')
 box('pad',[0,0,0],[.004,.021,.007],parent=push)
 xml.write(dst/'scene.xml',encoding='unicode')
 return str(dst/'scene.xml')
def sim(path,hz,act):
 model=mj.MjModel.from_xml_path(path);model.opt.timestep=1/hz
 d=mj.MjData(model);ids=[model.geom(k).name for k in range(model.ngeom)]
 samples=[];touch=[];gap=[];stop=[]
 for j in range(-hz//4,6*hz+1):
  t=j/hz;d.mocap_pos[0,0]=pusher(t if act else 0)
  mj.mj_step(model,d)
  if j<0:continue
  for c in d.contact:
   labels=[ids[i] for i in c.geom]
   if 'pad' in labels:touch.append(t)
   if 'endstop' in labels:stop.append(t)
   gap.append(float(c.dist))
  if j%(hz//30)==0:samples.append([t,*d.qpos,d.qvel[0],d.mocap_pos[0,0]])
 a=np.array(samples)
 return a,dict(hz=hz,touch=[min(touch),max(touch)] if touch else [],endstop=min(stop) if stop else None,vmax=a[:,-2].max(),xmax=a[:,1].max(),xmin=a[:,1].min(),end_x=a[-1,1],min_z=a[:,3].min(),max_abs_y=np.abs(a[:,2]).max(),deepest_m=-min(gap))
if __name__=='__main__':
 path=scene(.048)
 a,d=sim(path,1200,True);b,e=sim(path,2400,True);c,f=sim(path,1200,False)
 res=dict(nominal=d,refined=e,no_push=f,max_dx_pre_stop_mm=1000*np.max(abs(a[a[:,0]<2.1,1]-b[b[:,0]<2.1,1])))
 print(res);print(a[::15][:,[0,1,2,3,6,-2,-1]].round(4))
 dump(out(1)/'slope.json',res)
 tab(out(1)/'free.csv','t x y z qw qx qy qz hatch lampL lampR fl fr rl rr vx pusher_x'.split(),a.tolist())
