from batch import *
import struct

import bpy,numpy as np
report={}
for path in sorted(A.glob('*.glb')):
 b=path.read_bytes();n=struct.unpack_from('<I',b,12)[0];j=json.loads(b[20:20+n]);blob=b[28+n:]
 assert len(b)==struct.unpack_from('<I',b,8)[0]
 assert all('bufferView' in im for im in j.get('images',[]))
 if len(j.get('animations',[]))>1:
  ch=[];sam=[]
  for clip in j['animations']:
   for a in clip['channels']:ch.append(dict(target=a['target'],sampler=a['sampler']+len(sam)))
   sam.extend(clip['samplers'])
  j['animations']=[dict(name='Release',samplers=sam,channels=ch)]
  js=json.dumps(j,separators=(',',':')).encode()
  js+=b' '*(-len(js)%4)
  path.write_bytes(struct.pack('<4sIII4s',b'glTF',2,28+len(js)+len(blob),len(js),b'JSON')+js+struct.pack('<I4s',len(blob),b'BIN\0')+blob)
 bpy.ops.wm.read_factory_settings(use_empty=True)
 sc=bpy.context.scene;sc.render.fps=30
 bpy.ops.import_scene.gltf(filepath=str(path))
 def measure():
  graph=bpy.context.evaluated_depsgraph_get()
  points=[];parts={}
  for raw in sc.objects:
   if raw.type!='MESH':continue
   o=raw.evaluated_get(graph);co=np.empty(3*len(o.data.vertices),np.float32);o.data.vertices.foreach_get('co',co);T=np.array(o.matrix_world)
   v=(co.reshape(-1,3)@T[:3,:3].T+T[:3,3])*1000;assert np.isfinite(v).all()
   points.append(v);parts[raw.name]=v.astype(np.float32)
  p=np.vstack(points)
  return p,parts
 sc.frame_set(0);points,parts=measure()
 report[path.name]=row=dict(sha=sha(path),nodes=len(sc.objects),vertices=len(points),bounds_mm=[points.min(0),points.max(0)],materials=len(bpy.data.materials),textures=len(j.get('images',[])),actions=len(j.get('animations',[])))
 if 'recovery' in path.name:
  end=read(S/'mode.json')['count']-1;sc.frame_set(end);p,_=measure()
  row.update(channels=len(j['animations'][0]['channels']),end_frame=end,max_motion_mm=np.linalg.norm(p-points,axis=1).max())
  assert row['max_motion_mm']>5
 elif path.stem!='Interior':
  np.savez_compressed(R/'points.npz',**parts)
 for im in bpy.data.images:
  if im.name not in ['Render Result','Viewer Node']:assert im.size[0]>0
for path in sorted(A.glob('*.blend')):
 bpy.ops.wm.open_mainfile(filepath=str(path))
 sc=bpy.context.scene
 imgs=[im for im in bpy.data.images if im.type=='IMAGE']
 assert all(im.packed_file or im.source=='GENERATED' for im in imgs)
 report[path.name]=dict(objects=len(sc.objects),textures=len(imgs),end=sc.frame_end,unit=sc.unit_settings.system,sha=sha(path))
dump(E/'asset_check.json',report);print(report)
