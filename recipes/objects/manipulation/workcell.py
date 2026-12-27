"""Bake the same metric mesh, rigid poses and sampled soft/particle surfaces into portable Blender scenes."""
from common import *
bpy=bpyinit()
from stage import *
from mathutils import Matrix,Vector
def make(i):
 bpy.ops.wm.read_factory_settings(use_empty=True)
 sc=bpy.context.scene;sc.unit_settings.system='METRIC';sc.render.fps=30
 sc.frame_start=1;n=spec(i,True)[2];sc.frame_end=n
 def group(name):
  c=bpy.data.collections.new(name);sc.collection.children.link(c);return c
 objcol=group('01 | Object');robots=[group('02 | PiPER A'),group('03 | PiPER B')];env=group('04 | Bench');liq=group('05 | DFSPH cache') if i==2 else None
 @lru_cache(None)
 def shader(c,t):
  m=bpy.data.materials.new('Water' if t==9 else 'Glass PET' if t==8 else 'Finish %d'%t)
  m.use_nodes=True;links=m.node_tree.links;nodes=m.node_tree.nodes
  bs=nodes['Principled BSDF'];m.diffuse_color=tuple((float(v)/255)**2.2 for v in c)+(1.,)
  bs.inputs['Base Color'].default_value=m.diffuse_color
  bs.inputs['Roughness'].default_value={1:.24,2:.93,3:.75,4:.32,5:.32,6:.33,8:.063,9:.035}.get(t,.41)
  if t==2:bs.inputs['Sheen Weight'].default_value=.33
  if t in [4,5,6]:
   f=['wrap.png','top.png','sleeve.png'][t-4];node=nodes.new('ShaderNodeTexImage')
   img=bpy.data.images.load(str(old(2 if t==6 else 3)/'assets'/f));img.pack();node.image=img
   links.new(node.outputs['Color'],bs.inputs['Base Color'])
  if t in [8,9]:
   bs.inputs['Transmission Weight'].default_value=.982
   bs.inputs['IOR'].default_value=1.333 if t==9 else 1.51
   bs.inputs['Base Color'].default_value=(.991,.996,1.,1.)
  return m
 def make_mesh(label,p,col):
  v,f,c,t,M=p;m=bpy.data.meshes.new(label);m.from_pydata(v[:,:3]*.001,[],f);m.update()
  m.polygons.foreach_set('use_smooth',np.ones(len(f),bool))
  if t in (4,5,6):
   l=m.uv_layers.new(name='UVMap');idx=np.empty(len(m.loops),np.int32);m.loops.foreach_get('vertex_index',idx)
   l.data.foreach_set('uv',np.ascontiguousarray(v[idx,6:8],'f').ravel())
  m.materials.append(shader(tuple(c),t))
  o=bpy.data.objects.new(label,m);col.objects.link(o)
  if t==8:o.display_type='WIRE'
  return o
 def setpose(o,M,k,animate):
  loc,rot,_=Matrix(M.tolist()).decompose()
  if rot.dot(o.rotation_quaternion)<0:rot.negate()
  o.rotation_mode='QUATERNION';o.rotation_quaternion=rot;o.location=loc*.001
  if animate:
   o.keyframe_insert('location',frame=k+1);o.keyframe_insert('rotation_quaternion',frame=k+1)
 def morph(o,points,k):
  if o.data.shape_keys is None:o.shape_key_add(name='Basis')
  key=o.shape_key_add(name='Sample %03d'%k,from_mix=False)
  key.data.foreach_set('co',np.ascontiguousarray(points*.001,'f').ravel())
  step=5 if i==3 else 6
  for t in [max(0,k-step if k!=n-1 else ((k-1)//step)*step),k,min(k+step,n-1)]:
   key.value=float(k==t);key.keyframe_insert('value',frame=t+1)
 objs={};parents={};static={}
 Pcount=len(props(i,True))
 for k in range(n):
  d,cmds=plan(i,True,k);Ts=links(i,True)[k]
  if k==0:
   for h,(base,_,_,_) in enumerate(cmds):
    for p in stand(*base[0]):setpose(make_mesh('Riser',p,env),p[-1],k,False)
    for l,g,c in armdata():
     if (h,l) not in parents:
      par=bpy.data.objects.new(f'PiPER {h+1} / link {l}',None);robots[h].objects.link(par)
      par.empty_display_size=.012;parents[h,l]=par
     make_mesh('V100',part(*g,c),robots[h]).parent=parents[h,l]
   for p in props(i,True):setpose(make_mesh('Bench',p,env),p[-1],k,False)
  for (h,l),parent in parents.items():setpose(parent,Ts[h,l],k,True)
  if i==2 and (k==0 or 408<k<=633):
   idx=d['flow'];p=part(*water(True,idx),'FFFFFF',9)
   water_obj=make_mesh(f'Water {idx:03}',p,liq)
   for j,hidden in [(0,True),(k+1,False),(k+2 if idx not in (0,225) else 410 if idx==0 else n+1,True)]:
    water_obj.hide_render=hidden;water_obj.hide_viewport=hidden
    water_obj.keyframe_insert('hide_render',frame=j);water_obj.keyframe_insert('hide_viewport',frame=j)
  if i==4 and k and k!=n-1 and k%6:
   for o in objs.values():setpose(o,matrix(d['pos']),k,True)
   continue
  if i==3 and k and k!=n-1 and k%5:continue
  geo=obj(i,True,k,d)
  if i==1:
   pt=cmds[0][1] if d['pad'] else np.array([-222,0,65])
   geo.extend([box(pt+[17,0,-4],[8,42,14],'CF7554'),box(pt+[5,0,-9],[23,18,11],'384A54')])
  for h,p in enumerate(geo):
   v,f,c,t,M=p
   if t==9:continue
   if h not in objs:
    name=assets(i)[h][0] if h<len(assets(i)) else 'Accessory'
    if i==3 and t==3 and len(v)==13068:name='Sheet'
    o=make_mesh(name,p,objcol);objs[h]=o
    if k>0:
     for j,val in [(1,0.),(k,0.),(k+1,1.)]:
      o.scale=[val]*3;o.keyframe_insert('scale',frame=j)
   o=objs[h]
   if i==4 or (i==3 and t==3 and len(v)==13068):
    if i==3 or (k>0 and d['sag']>0):morph(o,v[:,:3],k)
   if i<=2 or i==4 or k==0:setpose(o,M,k,i!=3)
 for a in bpy.data.actions:
  for fc in a.fcurves:
   for key in fc.keyframe_points:key.interpolation='CONSTANT' if 'hide' in fc.data_path else 'LINEAR'
 def add(name,data,loc):
  o=bpy.data.objects.new(name,data);env.objects.link(o);o.location=loc;return o
 yaw,elev,tar,w=view(i,4,0,{},True)
 target=Vector(tar)*.001;cam=add('Main',bpy.data.cameras.new('Camera'),target+Vector(camera(yaw,elev,tar)[2,:3])*2.6)
 cam.rotation_euler=(target-cam.location).to_track_quat('-Z','Y').to_euler()
 cam.data.type='ORTHO';cam.data.ortho_scale=w*.0015;sc.camera=cam
 sc.render.resolution_x=1920;sc.render.resolution_y=1080;sc.render.resolution_percentage=100
 for k,(x,y,z,p) in enumerate([(-.7,-.68,1.3,36),(.9,-.4,.85,19),(.4,1.,1.5,41)]):
  l=add('Studio',bpy.data.lights.new('Softbox','AREA'),target+Vector((x,y,z)));l.data.size=.83;l.data.energy=p
  l.rotation_euler=(target-l.location).to_track_quat('-Z','Y').to_euler()
 sc.world=bpy.data.worlds.new('Soft grey');sc.world.color=(.35,.4,.45)
 floor=box([0,0,-7],[9000,9000,13.84],'BCC6CF');setpose(make_mesh('Floor',floor,env),floor[-1],0,False)
 sc.render.engine='CYCLES';sc.cycles.samples=20;sc.cycles.transmission_bounces=11;sc.cycles.use_denoising=True
 sc.render.filepath='//simulation_';sc.frame_set(1)
 for ar in bpy.context.screen.areas:
  if ar.type=='VIEW_3D':
   s=ar.spaces.active;s.clip_start=.0003;s.clip_end=90;s.overlay.show_overlays=False;s.shading.color_type='TEXTURE'
   s.region_3d.view_distance=w*.0014;s.region_3d.view_location=target;s.region_3d.view_rotation=cam.rotation_euler.to_quaternion()
 for frame,name in [[(1,'Approach'),(68,'Lift'),(225,'Deck'),(283,'Push'),(350,'Brake')],[(1,'Hold'),(58,'Twist'),(350,'Lift cap'),(409,'Pour'),(573,'Return')],[(1,'Grip'),(116,'Pull'),(206,'Separate'),(290,'Carry')],[(1,'Approach'),(106,'Lift'),(196,'Transfer'),(331,'Lower'),(397,'Release')]][i-1]:
  sc.timeline_markers.new(name,frame=frame)
 bpy.ops.wm.save_as_mainfile(filepath=str(out(i)/'PiPER.blend'),compress=True)
 bpy.ops.wm.open_mainfile(filepath=str(out(i)/'PiPER.blend'))
 sc=bpy.context.scene;assert sc.frame_end==n
 assert all(img.packed_file for img in bpy.data.images if img.source=='FILE' and img.type=='IMAGE')
 track=[]
 for j in [0,n//3,n//2,n-1]:
  sc.frame_set(j+1);T=links(i,True)[j]
  err=[]
  for h in range(len(T)):
   for l in range(9):
    objx=bpy.data.objects[f'PiPER {h+1} / link {l}']
    M=np.array(objx.matrix_world);M[:3,3]*=1000;err.append(np.max(abs(M-T[h,l])))
  assert max(err)<.001
  track.append([j,float(max(err))])
 weights=[]
 if i in (3,4):
  for j in ([155,157,160,227,347] if i==3 else [192,195,198,229,258]):
   sc.frame_set(j+1);sums=[sum(b.value for b in key.key_blocks[1:]) for key in bpy.data.shape_keys]
   weights.append([j,*sums]);assert abs(sums[0]-1)<.001,(j,sums)
 dump(out(i)/'scene_check.json',dict(weights=weights,objects=len(sc.objects),frames=n,checked_frame_max_link_transform_error_mm_or_matrix=track,bpy=bpy.app.version_string))
 print(i,n,len(sc.objects),flush=True)
for i in sys.argv[1:]:make(int(i))
