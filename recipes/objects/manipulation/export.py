"""File bridge for use within V6. Stores the visual sampling trajectories, plus open-bottle states."""
from paths import *
from kin import urdf,parts
import shutil
def original():
 d={}
 for i,m in enumerate(parts()):
  for j,(x,f,c) in enumerate(m):
   k=f'{i}_{j}';d[k+'v']=x;d[k+'f']=f;d[k+'c']=c
 np.savez(R/'piper.npz',**d)
 dump(D/'robot.json',dict(urdf=urdf.name,sha256={p.name:sha(p) for p in urdf.parent.iterdir() if p.is_file()},tcp_mm=135,visual_pad_z_mm=[125.059,139.998],limits=limits,units='joint 1..6 rad, 7..8 m. Velocity per second.'))
def state(i,new):
 name='new' if new else 'same';clip,first,n=spec(i,new)
 rows=[]
 for j in range(n):
  d,arms=plan(i,new,j)
  row=dict(t_s=j/30)
  if not new:row.update(source_clip=clip,source_frame=j+first)
  for k,(base,point,r,gap) in enumerate(arms):
   x='AB'[k]
   for a,b in zip('xyz',point):row[f'{x}_TCP_{a}_mm']=b
   row[f'{x}_gap_mm']=gap*2
   for a,b in zip('xyzw',Rotation.from_matrix(r).as_quat()):row[f'{x}_rot_{a}']=b
  for k,v in d.items():
   if k=='ori':continue
   label=dict(q='recovery_q',angle='tilt_deg',theta='cap_yaw_deg',wheel='wheel_rad',v='vx_m_s',feed='feed_mm',flow='liquid_frame').get(k,k)
   if np.isscalar(v):row[label]=v
   else:
    for a,b in zip('xyz',v):row[f'{label}_{a}_mm']=b
  rows.append(row)
 tab(out(i)/(name+'_targets.csv'),list(rows[0]),[list(r.values()) for r in rows])
if __name__=='__main__':
 original()
 if 'robot' not in sys.argv:
  for i in range(1,5):
   for new in [False,True]:state(i,new)
   src=old(i)
   check=read(src/'evaluation/freeze.json')['sha256']
   assert all(sha(src/p)==v for p,v in check.items())
   dump(out(i)/'parent.json',dict(approved_version=src.name,stage_A_manifest=sha(src/'evaluation/freeze.json'),verified_count=len(check),parameters=read(src/'evaluation/best_params.json'),independent_new_action=False))
  folder=out(2)/'fluid';folder.mkdir(exist_ok=True)
  for src in [R/name for name in ['openPET.obj','openPET.urdf','glass.obj','glass.urdf','open2.npz']]:
   shutil.copy2(src,folder/src.name)
  dump(folder/'variants.json',dict(selected='open2.npz',sha256={p.name:sha(p) for p in R.glob('open*.npz')},volume_ml=272.000378,seed=146,hz=1200,mu=.0008,solver='Genesis 1.6.0 DFSPH, GPU, 4 parallel open containers, gravity compensated prescribed rigid boundary',selection='maximize received particle count after righting, then minimize spill, then smaller tilt'))
