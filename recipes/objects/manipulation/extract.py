"""Snapshot approved modelling layers, retopologise cap bore and build conjugate threaded pair."""
from common import *
bpy=bpyinit()
import numpy as np
def thread(internal):
 # 6.4mm pitch in axial section, opposed starts; no sense reversal when assembled.
 N=300;pts=[];faces=[]
 for j,t in enumerate(np.linspace(0,1,N+1)):
  z=208.45+7.55*t;a=2*np.pi*(z-208.45)/6.4+np.pi*internal
  root,tip=(15.31,14.46) if internal else (14.03,14.97)
  top=root+(tip-root)*(.1+.9*min(1,t*18,(1-t)*18))
  for r,dz in [(root,-.63),(top,-.265),(top,.265),(root,.63)]:
   pts.append([r*np.cos(a),r*np.sin(a),z+dz-207*internal])
  if j:
   for h in range(4):
    p=j*4+h;q=j*4+(h+1)%4
    faces.append([p-4,p,q,q-4])
 faces.extend([[0,1,2,3],[N*4+3,N*4+2,N*4+1,N*4]])
 if internal:faces=[f[::-1] for f in faces]
 name='Internal RH' if internal else 'External RH'
 m=bpy.data.meshes.new(name);m.from_pydata(np.array(pts)*.001,[],faces);m.update()
 o=bpy.data.objects.new(name,m);bpy.data.collections['01 | Water'].objects.link(o)
 o.parent=bpy.data.objects['Closure' if internal else 'Water']
 m.materials.append(bpy.data.materials['White HDPE' if internal else 'PET'])
def neck():
 o=bpy.data.objects
 bpy.data.objects.remove(o['External thread'],do_unlink=True)
 for v in o['Cap'].data.vertices:
  r=v.co.xy.length
  if .01448<r<.01461:
   v.co.x*=.01528/r;v.co.y*=.01528/r
 thread(False);thread(True)
 for x in list(o):
  if x.name.startswith(('Static free','Droplet')):bpy.data.objects.remove(x,do_unlink=True)
 bpy.ops.object.select_all(action='DESELECT')
 for x in bpy.data.collections['01 | Water'].objects:x.select_set(True)
 bpy.ops.export_scene.gltf(filepath=str(out(2)/'Threaded.glb'),use_selection=True,export_format='GLB',export_animations=False)
 bpy.ops.wm.save_as_mainfile(filepath=str(out(2)/'Threaded.blend'),compress=True)
 cols=bpy.data.objects['Closure'];sc=bpy.context.scene
 for j in range(408):
  from paths import screw
  grip,p,t,arm=screw(j/30)
  cols.location=(p-[0,0,8])*.001;cols.rotation_euler[2]=np.radians(t)
  for k in ['location','rotation_euler']:cols.keyframe_insert(k,frame=j+1)
 sc.frame_start=1;sc.frame_end=408;sc.frame_set(1)
 bpy.ops.export_scene.gltf(filepath=str(out(2)/'Unscrew.glb'),use_selection=True,export_format='GLB',export_animations=True,export_animation_mode='SCENE')
def extract(i,n):
 bpy.ops.wm.open_mainfile(filepath=str(old(i)/'assets'/(n+'.blend')))
 if i==2:neck()
 sc=bpy.context.scene;sc.frame_set(1)
 data={};meta=[]
 for o in sc.objects:
  if o.type!='MESH' or o.parent is None or o.hide_render:continue
  m=o.data;m.calc_loop_triangles()
  mcalc=np.array(o.matrix_world) if i!=4 else np.eye(4)
  def pts(v):
   x=np.empty(len(v)*3,np.float32);v.foreach_get('co',x)
   return (1000*(x.reshape(-1,3)@mcalc[:3,:3].T+mcalc[:3,3])).astype('f')
  co=pts(m.vertices)
  normals=np.empty(len(m.vertices)*3,np.float32);m.vertices.foreach_get('normal',normals)
  f=np.empty(3*len(m.loop_triangles),np.int32);m.loop_triangles.foreach_get('vertices',f)
  uv=np.zeros((len(co),2),np.float32)
  if m.uv_layers:
   a=m.uv_layers.active.data;v=np.empty(2*len(a),np.float32);a.foreach_get('uv',v)
   idx=np.empty(len(m.loops),np.int32);m.loops.foreach_get('vertex_index',idx);uv[idx]=v.reshape(-1,2)
  mat=m.materials[0];k=str(len(meta));color=np.rint(np.power(mat.diffuse_color[:3],1/2.2)*255).astype(int)
  data[k+'v']=np.c_[co,normals.reshape(-1,3)@mcalc[:3,:3].T,uv].astype('f');data[k+'f']=f.reshape(-1,3)
  shapes={}
  if m.shape_keys:
   for key in m.shape_keys.key_blocks[1:]:
    tag=k+'s'+key.name;shapes[key.name.split()[-1]]=tag;data[tag]=pts(key.data)
  meta.append(dict(obj=o.name,parent=o.parent.name,color=color,material=mat.name,shapes=shapes))
 dump(R/f'asset{i}.json',meta);np.savez(R/f'asset{i}.npz',**data)
 print(i,len(meta),sum(len(v) for k,v in data.items() if k.endswith('f')))
for i,n in enumerate(['RX7','Wahaha','Tissue_recovery','Shark_recovery'],1):extract(i,n)
