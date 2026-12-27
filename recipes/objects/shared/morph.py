# Executed within make.py. Every morph target shares topology, no 2D image warping.
def bake_mode(deform,knots,target,width,view):
 q=np.loadtxt(S/'states.csv',delimiter=',',skiprows=1)[:,2];sc.frame_start=1;sc.frame_end=len(q)
 qlist=np.array(sorted(set(knots+[0.])))
 assert q.min()>=qlist[0] and q.max()<=qlist[-1]
 look(view,target);camera.data.ortho_scale=width/1000
 for o in list(assembly.objects):
  if o.type!='MESH':continue
  co=np.empty(3*len(o.data.vertices),np.float32);o.data.vertices.foreach_get('co',co)
  xyz=co.reshape(-1,3).astype(float)*1e3
  if np.allclose(deform(o,xyz.copy(),1),xyz):continue
  o.shape_key_add(name='Basis')
  for j,value in enumerate(qlist):
   if not value:continue
   key=o.shape_key_add(name='Mode %+.3f'%value,from_mix=False)
   points=deform(o,xyz.copy(),value)
   assert np.isfinite(points).all()
   key.data.foreach_set('co',(points*.001).astype(np.float32).ravel())
   for i,weight in enumerate(np.interp(q,qlist,np.eye(len(qlist))[j])):
    key.value=weight;key.keyframe_insert('value',frame=i+1)
  if o.data.shape_keys.animation_data:
   for f in o.data.shape_keys.animation_data.action.fcurves:
    for pt in f.keyframe_points:pt.interpolation='LINEAR'
 sc.frame_set(1);bpy.context.view_layer.update()
 if quick:
  render('load',True);return
 save(sceneid+'_recovery');save_glb(sceneid+'_recovery',True)
 render('load');sc.cycles.samples=4
 for i in range(len(q)):
  sc.frame_set(i+1);render('seq%03d'%i,True)
