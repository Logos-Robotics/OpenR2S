"""Conservative visual planning proxies in world coordinates. No dynamic contacts inferred."""
from batch import *

import bpy,numpy as np
from scipy.spatial import ConvexHull
assert num in [3,4]
folder=S/'hulls';folder.mkdir(exist_ok=True)
name='Tissue' if num==3 else 'Shark'
def emit(path,clusters):
 start=1
 with path.open('w',encoding='ascii') as f:
  f.write('# metres | world Z up | closed oriented hulls, groups may overlap\n')
  for label,pts in clusters.items():
   a=np.vstack(pts)
   h=ConvexHull(a)
   i=h.vertices;remap=np.zeros(len(a),int);remap[i]=np.arange(len(i))+start
   q=h.simplices.copy();v=a[q]
   m=(np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0])*h.equations[:,:3]).sum(1)<0;q[m]=q[m,::-1]
   assert h.volume>0
   f.write('o '+label+'\n')
   np.savetxt(f,a[i],fmt='v %.9g %.9g %.9g')
   np.savetxt(f,remap[q],fmt='f %d %d %d')
   start+=len(i)
   rows.append([path.name,label,*a.min(0),*a.max(0),h.volume,len(i),len(q)])
rows=[]
for suffix in ['','_recovery']:
 bpy.ops.wm.open_mainfile(filepath=str(A/(name+suffix+'.blend')))
 sc=bpy.context.scene
 for t in range(1,sc.frame_end+1 if suffix else 2):
  sc.frame_set(t);graph=bpy.context.evaluated_depsgraph_get();hulls={}
  for o in bpy.data.collections['01 | '+name].objects:
   n=o.name
   if not n.startswith(('Dorsal panel','Belly panel','Dorsal fin','Caudal fin','Pectoral fin','Loose leaf','Folded stack','Film','Base')):continue
   def verts(obj):
    m=obj.data;c=np.empty(len(m.vertices)*3,np.float32);m.vertices.foreach_get('co',c);return c.reshape(-1,3)
   v=verts(o);ob=o.evaluated_get(graph);T=np.array(ob.matrix_world)
   a=verts(ob)@T[:3,:3].T+T[:3,3];assert len(a)==len(v)
   def put(k,data):
    if len(data)>10:hulls.setdefault(k,[]).append(data)
   if 'panel' in n:
    index=np.digitize(v[:,0],[-.17,-.06,.03,.085,.14,.185])
    for j in range(7):put('body_%02d'%j,a[index==j])
   elif 'fin' in n:put(n.replace(' ','_'),a)
   elif 'leaf' in n:
    index=np.digitize(v[:,2],[.077,.105])
    for j in range(3):put('leaf_%02d'%j,a[index==j])
   else:put('pack',a)
  emit(folder/('rest.obj' if not suffix else 't%03d.obj'%t),hulls)
tab(E/'hulls.csv',['file','group','xmin_m','ymin_m','zmin_m','xmax_m','ymax_m','zmax_m','volume_m3','vertices','triangles'],rows)
print(len(rows),min(r[4] for r in rows))
