"""Independent spatial screen on the original PiPER V100 meshes at 4 samples per output interval."""
from stage import *
from scipy.spatial import ConvexHull
from kin import allverts
from itertools import product
from pour import CUP
def hull(v):
 v=np.unique(np.asarray(v,dtype='f'),axis=0)
 return v[ConvexHull(v).vertices]
hulls=[hull(allverts(k)*1000) for k in range(9)]
U=np.array([p for p in product([-1.,0.,1.],repeat=3) if p>(0,0,0)])
U=np.vstack([np.eye(3),U/np.linalg.norm(U,axis=1,keepdims=True)])
def bounds(v,T):
 a=T[:,:3,:3];c=T[:,:3,3]@U.T
 d=v@np.ascontiguousarray(a.transpose(0,2,1)@U.T,dtype='f')
 return np.stack([d.min(1)+c,d.max(1)+c],1)
def margin(b,c):
 return np.maximum(b[:,0]-c[:,1],c[:,0]-b[:,1]).max(1)
def summary(d):
 return dict(min_projection_gap_mm=float(d.min()),critical_s=float(np.argmin(d)/120),unresolved=int((d<=0).sum()))
def run(i,new):
 f='new' if new else 'same';o=out(i)
 Q=np.loadtxt(o/(f+'_ik.csv'),skiprows=1,delimiter=',')
 T=links(i,new);n,k=T.shape[:2]
 ts=np.arange(4*(n-1)+1)/120
 diag=dict(rate=120,interval='linear joint interpolation then FK',arms=[],samples=len(ts),limitations='13 independent projection axes, negative or zero means inconclusive. Adjacent links omitted. Does not establish continuous collision safety or force closure.')
 boxes=[];allT=[]
 for h in range(k):
  q=Q[:,h*8+1:h*8+9];sub=np.stack([np.interp(ts,Q[:,0],x) for x in q.T],1)
  B=T[0,h,0]
  frames=np.array([fk(x) for x in sub])
  frames[:,:,:3,:]=B[:3,:3]@frames[:,:,:3,:]
  frames[:,:,:3,3]=frames[:,:,:3,3]*1e3+B[:3,3]
  assert np.max(abs(frames[::4]-T[:,h]))<1e-4
  b=np.array([bounds(v,frames[:,l]) for l,v in enumerate(hulls)]);boxes.append(b);allT.append(frames)
  pairs={}
  for a in range(9):
   for l in range(a+2,9):
    if (a,l)==(6,8):continue
    r=margin(b[a],b[l])
    if r.min()<=0:pairs[f'{a}-{l}']=summary(r)
  diag['arms'].append(dict(self_unresolved=pairs,min_link_z_mm=b[1:,:,0,2].min(),min_finger_z_mm=b[7:,:,0,2].min(),min_nonbase_mm=b[2:,:,0,2].min(),base=B[:3,3]))
 if k==2:
  diag['cross']=summary(np.min([margin(b,c) for b in boxes[0] for c in boxes[1]],0))
 if i==2 and new:
  v,_,_,_,m=next(g for g in obj(2,True,0,plan(2,True,0)[0]) if g[3]==8 and g[4][0,3]>220)
  cup=bounds(hull(v[:,:3]),m[None])
  diag['robot_to_cup']=summary(np.min([margin(b,cup) for bb in boxes for b in bb],0))
  coords=hull(np.vstack([g[3][:,:3] for g in assets(2) if g[0] in ['static','label','outer']]))
  x,z,a=motion(ts-13.6,.145,124).T
  rot=Rotation.from_euler('y',a[:,None]).as_matrix()
  center=np.c_[1000*x,0*x,1000*z]
  v=coords@rot.transpose(0,2,1)+center[:,None,:]-rot[:,None,:,2]*116.5
  overlap=np.hypot(v[:,:,0]-242,v[:,:,1])<=51.01
  diag['vessel_vertices_above_cup_lip_mm']=float(v[:,:,2][overlap].min()-123.5)
  # Angular progression is locked while the cap follows the 6.4 mm/turn helical pair.
  u=np.array([[p[2],p[1][2],p[3][3]] for p in (screw(t) for t in np.arange(0,13.61,1/1200))])
  active=np.flatnonzero(np.diff(u[:,0])>1e-10)
  diag['thread']=dict(total_deg=u[-1,0],pitch_mm=6.4,rise_mm=u[active[-1]+1,1]-215,rotating_with_open_gripper=int(sum(u[active,2]>16.82001)),closed_bore_to_outer_crest_mm=15.28-14.97,minimum_pitch_flank_axial_gap_mm=6.4/2-2*.63,cap_grip_mm=33.64,bottle_grip_mm=66)
  p=np.load(R/'open2.npz');w=p['world'][-1]
  rad=np.interp(w[:,2],*CUP.T)*np.cos(np.pi/48)
  diag['final_cup_radial_margin_mm']=1000*min(rad-np.hypot(w[:,0]-.242,w[:,1]))
  diag['final_cup_vertical_margin_mm']=1000*min(w[:,2].min()-.006,.123-w[:,2].max())
  diag['cup_final_count']=int(np.sum((np.hypot(w[:,0]-.242,w[:,1])<rad)&(w[:,2]>.006)&(w[:,2]<.123)))
 if i==4 and new:
  # Material vertices evaluated with the same bounded sag field. Verify the entire envelope over the rim.
  verts=np.vstack([g[3][:,:3] for g in assets(4)])
  x,y,z=verts.T
  drop=24*(1-np.exp(-((x+82)**2+(y+128)**2)/6500))*(1-np.exp(-((x-159)**2+y*y)/4600))
  rows=[]
  for t in ts:
   lift=175*pulse(t,3.5,6.22,10.58,13.03);off=440*step(t,6.44,10.46)
   if off+y.max()<235 or off+y.min()>249:continue
   q=(abs(y+off-242)<7.01)
   if q.any():rows.append([t,float((z[q]+15+lift-drop[q]*lift/175).min()-107.5)])
  diag['loaded_min_over_rim_mm']=min(x[1] for x in rows)
  diag['bin_rest_clearance_xy_mm']=[301-max(abs(x)),191-max(abs(y))]
  diag['lift_mm']=175;diag['bench_travel_mm']=440
  bar=box([0,242,54],[630,14,108],'666666')
  obs=bounds(bar[0][:,:3],bar[-1][None])
  diag['arms_vs_near_rim']=summary(np.min([margin(b,obs) for bb in boxes for b in bb],0))
 dump(o/(f+'_clearance.json'),diag)
 print(i,f,[list(a['self_unresolved']) for a in diag['arms']],{k:v for k,v in diag.items() if k not in ['arms','limitations','interval','samples','rate']},flush=True)
if __name__=='__main__':
 for i in range(1,5):
  for new in [False,True]:run(i,new)
