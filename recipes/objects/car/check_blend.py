"""Mesh-level diagnostic of the imported visuals, not a contact engine."""
from pathlib import Path
import os,sys,json,math
p=Path(__file__).resolve().parent;root=Path(__import__('os').environ.get('OPENR2S_WORK','work')).resolve()
os.environ.setdefault('BLENDER_USER_RESOURCES',str(p/'_session'))

import bpy,numpy as np
from mathutils.bvhtree import BVHTree
from mathutils import Matrix
from collections import Counter
D=p.parent if p.name=='simulation' else root/'delivery/objects/OBJ01/v04'
out=D/'assets';ev=D/'evaluation'
report={}
for name in ['RX7_roll','RX7']:
 bpy.ops.wm.open_mainfile(filepath=str(out/(name+'.blend')))
 sc=bpy.context.scene;sc.frame_set(sc.frame_end)
 report[name]=dict(objects=len(sc.objects),end_frame=sc.frame_end,final_x=bpy.data.objects['RX7_FD3S_1-32'].location.x)
def group(link):
 pts=[];faces=[];tags=[]
 for o in bpy.data.objects[link].children:
  m=o.data;off=len(pts);m.calc_loop_triangles()
  pts.extend([o.matrix_world@v.co*1000 for v in m.vertices])
  faces.extend([tuple(k+off for k in t.vertices) for t in m.loop_triangles]);tags.extend([o.name]*len(m.loop_triangles))
 return pts,faces,tags
v,f,t=group('Frame');bvh=BVHTree.FromPolygons(v,f,all_triangles=True)
for name,degrees in [('Tailgate',43),('Lamp_L',-27),('Lamp_R',-27),('Wheel_FL',360),('Wheel_FR',360),('Wheel_RL',360),('Wheel_RR',360)]:
 u,g,s=group(name);pivot=bpy.data.objects[name].location*1000
 data=[]
 for angle in np.linspace(0,degrees,13):
  rot=Matrix.Rotation(math.radians(angle),3,'Y')
  child=BVHTree.FromPolygons([rot@(x-pivot)+pivot for x in u],g,all_triangles=True)
  pairs=bvh.overlap(child)
  cnt=Counter(t[i].split('.')[0]+' / '+s[j].split('.')[0] for i,j in pairs)
  data.append(dict(angle=angle,overlaps=len(pairs),parts=cnt))
 print(name,data[0],data[6],data[-1],flush=True);report[name]=data
for glb in sorted(out.glob('*.glb')):
 bpy.ops.wm.read_factory_settings(use_empty=True)
 bpy.ops.import_scene.gltf(filepath=str(glb))
 obs=[o for o in bpy.context.scene.objects if o.type=='MESH']
 assert obs
 report[glb.name]=dict(imported_meshes=len(obs),materials=len(bpy.data.materials),actions=len(bpy.data.actions))
 if glb.name=='RX7_roll.glb':
  sc=bpy.context.scene;sc.render.fps=30;sc.frame_set(39)
  report[glb.name]['end_x_m']=bpy.data.objects['RX7_FD3S_1-32'].location.x
(ev/'asset_check.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
print('VALIDATED')
