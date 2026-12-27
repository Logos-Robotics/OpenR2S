from batch import *
sys.path.append(str(ROOT))
import bpy,numpy as np
from mathutils import Vector
from rsi_fluid.model import Case
from rsi_fluid.surface import surface
from rsi_fluid.pipeline import inspect_clip,verify_run
case=Case(S/'flip/case.json')
receipt=verify_run(case,S/'fit')
pts,info=inspect_clip(case,'fit',6,S/'fit/clip6.npz')
n,dx=case.resolution('fit')
track=np.load(S/'fit/clip6.npz')['motion']
bpy.ops.wm.open_mainfile(filepath=str(A/'Wahaha.blend'))
sc=bpy.context.scene
sc.frame_start=1;sc.frame_end=len(pts)
bottle=bpy.data.objects['Water']
for name in ['Static free surface','Bilingual wrap']:
 o=bpy.data.objects[name];o.hide_render=True;o.hide_viewport=True
parent=bpy.data.objects.new('Prescribed pivot',None);sc.collection.objects.link(parent)
parent.location.z=.2;parent.empty_display_size=.008
bottle.parent=parent;bottle.location.z=-(case.vessel.pivot+case.vessel.base)*.001
bpy.data.objects['Clear body and five-foot base'].display_type='WIRE'
group=bpy.data.collections.new('DFSPH • 30 fps');sc.collection.children.link(group)
fluid=bpy.data.materials.new('Liquid • contrast');fluid.use_nodes=True;fluid.diffuse_color=(.04,.40,.86,1)
bs=fluid.node_tree.nodes['Principled BSDF']
bs.inputs['Base Color'].default_value=fluid.diffuse_color;bs.inputs['IOR'].default_value=1.333;bs.inputs['Roughness'].default_value=.12;bs.inputs['Transmission Weight'].default_value=.48
table=[]
for k,p in enumerate(pts):
 v,f,vol=surface(case.vessel,p,dx)
 m=bpy.data.meshes.new('Liquid %03d'%k);m.from_pydata(v,[],f);m.update()
 m.polygons.foreach_set('use_smooth',np.ones(len(f),bool))
 o=bpy.data.objects.new(m.name,m);group.objects.link(o);o.parent=parent;m.materials.append(fluid)
 for t,hide in [(0,True),(k+1,False),(k+2,True)]:
  o.hide_render=hide;o.hide_viewport=hide;o.keyframe_insert('hide_render',frame=t);o.keyframe_insert('hide_viewport',frame=t)
 parent.rotation_euler[1]=float(track[k,2]);parent.keyframe_insert('rotation_euler',frame=k+1)
 table.append([k+30,k+1,len(f),vol*1e6,vol/(n*dx**3)-1])
tab(E/'surface.csv',['source_frame','blend_frame','faces','ml','relative_error'],table)
cam=sc.camera;cam.location=(.025,-.55,.253);cam.data.ortho_scale=.359
cam.rotation_euler=(Vector((0,0,.2))-cam.location).to_track_quat('-Z','Y').to_euler()
for ob in sc.objects:
 if ob.type=='LIGHT':ob.location.z+=.087
for ar in bpy.context.screen.areas:
 if ar.type=='VIEW_3D':
  space=ar.spaces.active;space.region_3d.view_location=(0,0,.2);space.region_3d.view_rotation=cam.rotation_euler.to_quaternion();space.region_3d.view_distance=.42;space.shading.color_type='MATERIAL'
sc.frame_set(1);sc.render.filepath='//SPH_'
bpy.ops.wm.save_as_mainfile(filepath=str(A/'Wahaha_flip.blend'),compress=True)
bpy.ops.wm.open_mainfile(filepath=str(A/'Wahaha_flip.blend'));sc=bpy.context.scene
for i in range(len(pts)):
 sc.frame_set(i+1)
 shown=[o.name for o in bpy.data.collections['DFSPH • 30 fps'].objects if not o.hide_render]
 assert shown==['Liquid %03d'%i],(i,shown)
dump(E/'fluid_check.json',dict(**info,frames_visible_one=len(pts),max_surface_error=float(np.max(np.abs(np.array(table)[:,-1]))),receipt=receipt['key'],pilot_match_mm=1000*float(np.max(abs(np.load(S/'fit/clip6.npz')['world'][:5]-np.load(S/'test/clip6.npz')['world'])))))
sc.cycles.samples=9;sc.render.resolution_percentage=60
for i in [1,38,151]:
 sc.frame_set(i);sc.render.filepath=str(E/('sph%03d.png'%i));bpy.ops.render.render(write_still=True)
