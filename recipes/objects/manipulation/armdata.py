from common import *
bpy=bpyinit()
import bmesh,numpy as np
bpy.ops.wm.read_factory_settings(use_empty=True)
d=np.load(R/'piper.npz');pack={}
for k in d.files:
 if not k.endswith('v'):continue
 i,j=map(int,k[:-1].split('_'));g=k[:-1];x=d[k];f=d[g+'f'];c=d[g+'c']
 v=x[:,:3];n=x[:,3:6]
 if len(f)>900 and i<=6:
  m=bpy.data.meshes.new(k);m.from_pydata(v,[],f)
  b=bmesh.new();b.from_mesh(m);bmesh.ops.remove_doubles(b,verts=list(b.verts),dist=.000005)
  b.to_mesh(m);b.free()
  o=bpy.data.objects.new(k,m);bpy.context.scene.collection.objects.link(o)
  mod=o.modifiers.new('Display','DECIMATE');mod.ratio=max(.055,400/len(f))
  ob=o.evaluated_get(bpy.context.evaluated_depsgraph_get());a=ob.data
  v=np.array([v.co[:] for v in a.vertices]);n=np.array([v.normal[:] for v in a.vertices])
  a.calc_loop_triangles();f=np.array([t.vertices[:] for t in a.loop_triangles])
 if len(f)==0:continue
 level=np.interp(c[0]*255,[0,36,86,128,150,200,250],[31,44,75,125,174,216,241])
 if i in (0,1,3,7,8) and 143<c[0]*255<155:level=[74,102,0,107,0,0,0,82,82][i]
 color=[212,53,35] if c[0]>c[1]+.15 else [level-6,level+1,level+9]
 pack[g+'v']=np.c_[v*1000,n,np.zeros((len(n),2))].astype('f');pack[g+'f']=f.astype('i');pack[g+'c']=color
np.savez(R/'links.npz',**pack);print(sum(len(f) for k,f in pack.items() if k.endswith('f')))
