"""Bake the 39 sampled MuJoCo states. No footage or target array is read here."""
import sys,os
from pathlib import Path
p=Path(__file__).resolve().parent
root=Path(__import__('os').environ.get('OPENR2S_WORK','work')).resolve()
os.environ.setdefault('BLENDER_USER_RESOURCES',str(p/'_session'))

import bpy,numpy as np
from mathutils import Vector
D=p.parent if p.name=='simulation' else root/'delivery/objects/OBJ01/v04'
R=Path(os.environ.get('RX7_RUN',str(root/'records/objects/OBJ01/r04' if p.name!='simulation' else D/'recheck')))
frames=R/'drive';frames.mkdir(exist_ok=True,parents=True)
bpy.ops.wm.open_mainfile(filepath=str(D/'assets/RX7.blend'))
ob=bpy.data.objects;sc=bpy.context.scene;ch=ob['RX7_FD3S_1-32']
a=np.loadtxt(D/'evaluation/mujoco_state.csv',delimiter=',',skiprows=1)[::40]
assert len(a)==39
sc.frame_start=1;sc.frame_end=len(a);sc.render.fps=30
for frame,row in enumerate(a,1):
 ch.location=row[9:12];ch.rotation_mode='QUATERNION';ch.rotation_quaternion=row[12:16]
 for prop in ['location','rotation_quaternion']:ch.keyframe_insert(data_path=prop,frame=frame)
 for n,v,sg in zip(('Tailgate','Lamp_L','Lamp_R','Wheel_FL','Wheel_FR','Wheel_RL','Wheel_RR'),row[16:],[1,-1,-1,1,1,1,1]):
  o=ob[n];o.rotation_euler[1]=v*sg;o.keyframe_insert(data_path='rotation_euler',frame=frame)
for act in bpy.data.actions:
 for curve in act.fcurves:
  for pt in curve.keyframe_points:pt.interpolation='LINEAR'
sc.frame_set(1)
bpy.ops.object.select_all(action='DESELECT')
for o in [ch,*ch.children_recursive]:o.select_set(True)
bpy.ops.export_scene.gltf(filepath=str(D/'assets/RX7_roll.glb'),use_selection=True,export_format='GLB',export_yup=True,export_animations=True,export_animation_mode='SCENE',export_force_sampling=True)
cam=sc.camera;cam.data.type='ORTHO';cam.data.ortho_scale=.361;target=Vector((.097,0,.015))
cam.location=target+Vector((-.123,.47,.284));cam.rotation_euler=(target-cam.location).to_track_quat('-Z','Y').to_euler()
m=bpy.data.materials.new('Scale marks');m.diffuse_color=(.34,.35,.35,1)
for i in range(-2,12):
 bpy.ops.mesh.primitive_cube_add(size=1,location=(i*.025,-.066,.00003))
 z=bpy.context.object;z.name='25mm tick';z.dimensions=(.00062,.009 if i%2==0 else .005,.00004);z.data.materials.append(m)
sc.render.filepath='//motion_';sc.render.resolution_x=960;sc.render.resolution_y=520
sc.cycles.samples=4;sc.render.use_persistent_data=True;sc.render.threads_mode='FIXED';sc.render.threads=9
bpy.ops.wm.save_as_mainfile(filepath=str(D/'assets/RX7_roll.blend'),compress=True)
for i in range(1,40):
 sc.frame_set(i);sc.render.filepath=str(frames/('%03d.png'%i));bpy.ops.render.render(write_still=True)
print('BAKED',len(a),flush=True)
