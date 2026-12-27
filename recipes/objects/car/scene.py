"""Build metric MJCF. Meshgeoms do not collide. Contact primitives carry wheel/ground interactions."""
from media import *
from shape import cfg,colors
from xml.etree.ElementTree import Element,SubElement as sub,ElementTree,indent
sim=D/'simulation'
def vec(v):return ' '.join(f'{x:.10g}' for x in v)
def create():
 d=np.load(R/'geometry.npz');pt=d['v'];id=d['id'];f=d['f'];nm=d['names'];mi=d['mids'].reshape(-1,3)[:,0];piv=d['pivots']
 mj=Element('mujoco',model='FD3S_132')
 sub(mj,'compiler',angle='radian',meshdir='mesh',inertiafromgeom='false',autolimits='true')
 sub(mj,'option',timestep=str(1/1200),gravity='0 0 -9.81',integrator='implicitfast',cone='elliptic',iterations='60',tolerance='1e-11')
 asset=sub(mj,'asset')
 world=sub(mj,'worldbody')
 sub(world,'light',pos='.1 .12 .4',dir='0 -.2 -1')
 sub(world,'camera',name='bench',pos='.09 -.45 .22',xyaxes='1 0 0 0 .45 .89',fovy='32')
 sub(world,'geom',type='plane',name='wood',size='.6 .4 .018',rgba='.48 .335 .185 1',friction='.8 .001 .00001',solref='.0025 1',solimp='.97 .99 .0002')
 sub(mj,'statistic',center='.092 0 .01',extent='.37')
 main=sub(world,'body',name='car',pos='0 0 0');sub(main,'freejoint',name='chassis')
 framekg=cfg['mass_kg']-.032
 sub(main,'inertial',pos='-.002 0 .016',mass=str(framekg),diaginertia='0.000031 0.000135 0.000155')
 def box(o,n,xyz,half):
  sub(o,'geom',name=n,type='box',pos=vec(np.array(xyz)*.001),size=vec(np.array(half)*.001),group='3',rgba='.2 .5 .6 0')
 box(main,'bottom',[0,0,12],[61,16,8]);box(main,'door',[0,0,14],[26,25,9])
 box(main,'cab',[-5,0,29],[18,17.5,7.5])
 box(main,'front_bumper',[59.6,0,11],[6.8,22.5,6.25])
 box(main,'rear_bumper',[-59,0,13.2],[7.15,22.9,6.55])
 for s in [-1,1]:box(main,'sill'+str(s),[-36,s*23,23.92],[17.4,2.45,1])
 md=sim/'mesh';md.mkdir(exist_ok=True)
 for j,n in enumerate(nm):
  wheel=n.startswith('Wheel');gate=n=='Tailgate'
  o=main if j==0 else sub(main,'body',name=n,pos=vec(piv[j]*.001))
  if wheel:
   rad=cfg['tire_radius_mm']*.001;half=cfg['tire_width_mm']*.0005
   sub(o,'joint',name=n+'_spin',type='hinge',axis='0 1 0')
   sub(o,'inertial',pos='0 0 0',mass='.005',diaginertia='2.2e-7 3.5e-7 2.2e-7')
   sub(o,'geom',name=n+'_tire',type='cylinder',euler='1.570796326795 0 0',size=vec([rad,half]),friction='.8 .001 .00001',solref='.0025 1',solimp='.97 .99 .0002',group='3',rgba='.13 .13 .13 0')
  elif j:
   sub(o,'joint',name=n+'_hinge',type='hinge',axis='0 1 0' if gate else '0 -1 0',range='0 '+str(np.deg2rad(cfg['hatch_open_deg' if gate else 'lamp_open_deg'])),damping='.001',stiffness='.1')
   sub(o,'inertial',pos='-.019 0 -.006' if gate else '.005 0 -.001',mass='.01' if gate else '.001',diaginertia='1.8e-6 1.4e-6 3e-6' if gate else '1.2e-8 1.5e-8 2e-8')
   if gate:box(o,'hatch',[-16,0,-5],[15,17,2.15]);box(o,'spoiler',[-36,0,-5],[2.5,20,.6])
   else:box(o,n+'_lid',[5.3,0,-1.1],[4.9,3.65,1.25])
  subset=(id[f[:,0]]==j)
  for k,col in enumerate(d['colors']):
   use=f[subset&(mi==k)]
   if not len(use):continue
   vert,idx=np.unique(use.ravel(),return_inverse=True);vert=(pt[vert]-piv[j])*.001;idx=idx.reshape(-1,3)
   key=n+'_'+col
   if np.linalg.matrix_rank(vert-vert.mean(0),tol=1e-9)<3:
    # Zero-volume printed detail. Rendered in the GLB and Blender assets.
    print('planar decoration omitted in MJCF:',key);continue
   with (md/(key+'.obj')).open('w') as file:
    np.savetxt(file,vert,'v %.9g %.9g %.9g')
    np.savetxt(file,idx+1,'f %d %d %d')
   sub(asset,'mesh',name=key,file=key+'.obj',inertia='shell',maxhullvert='70')
   rgb=bytes.fromhex(colors[col][0]);sub(o,'geom',type='mesh',mesh=key,group='2',contype='0',conaffinity='0',rgba=vec([q/255 for q in rgb]+[1]))
 indent(mj);ElementTree(mj).write(sim/'rx7.xml',encoding='unicode')
if __name__=='__main__':create()
