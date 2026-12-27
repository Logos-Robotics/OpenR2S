"""Build the editable metric Blender assembly and render the inspection views with Cycles."""
import sys,os
from pathlib import Path
base=Path(__file__).resolve().parent
root=Path(__import__('os').environ.get('OPENR2S_WORK','work')).resolve()

cfgdir=base/'_session'
os.environ.setdefault('BLENDER_USER_RESOURCES',str(cfgdir))
import bpy,numpy as np
from mathutils import Vector
from shape import *
D=base.parent if base.name=='simulation' else root/'delivery/objects/OBJ01/v04'
R=Path(os.environ.get('RX7_RUN',str(root/'records/objects/OBJ01/r04' if base.name!='simulation' else D/'recheck')))
R.mkdir(exist_ok=True,parents=True)
out=D/'assets'
args=sys.argv[1:];quick='draft' in args
bpy.ops.wm.read_factory_settings(use_empty=True)
sc=bpy.context.scene
sc.unit_settings.system='METRIC';sc.unit_settings.length_unit='MILLIMETERS'
def coll(n):
 c=bpy.data.collections.new(n);sc.collection.children.link(c);return c
def obj(n,d=None,p=None,col=None):
 o=bpy.data.objects.new(n,d);col.objects.link(o)
 if p:o.parent=p
 return o
def mat(n,hex,m,r,k):
 a=bpy.data.materials.new(n);a.use_nodes=True
 val=[int(hex[i:i+2],16)/255 for i in (0,2,4)]
 color=tuple(x/12.92 if x<=.04045 else ((x+.055)/1.055)**2.4 for x in val)+(1,)
 a.diffuse_color=color;a.metallic=m;a.roughness=r
 sh=a.node_tree.nodes.get('Principled BSDF')
 for name,val in [('Base Color',color),('Metallic',m),('Roughness',r),('Coat Weight',k),('Coat Roughness',.145)]:sh.inputs[name].default_value=val
 return a
materials={n:mat(n,*v) for n,v in colors.items()}
geo=build()
links={};cols={}
rootObj=obj('RX7_FD3S_1-32',col=coll('00 | Origin'))
for i,(n,c) in enumerate(parts.items()):
 co=cols[n]=coll(f'{i+1:02d} | {n}');o=links[n]=obj(n,p=rootObj,col=co)
 o.location=A(c)*scale*.001
 o.empty_display_size=.003
 o['function']='Drive via rotation_euler.y in radians' if n!='Frame' else 'Fixed shell'
rootObj.empty_display_size=.009
vtx={};verts=[];tris=[];ids=[];index=0;mids=[]
for (link,name,m,smooth),(v,f) in geo.items():
 mm=bpy.data.meshes.new(name)
 pt=A(v)*scale;loc=pt-A(parts[link])*scale
 mm.from_pydata(loc*.001,[],f);mm.update()
 mm.materials.append(materials[m])
 if smooth:mm.polygons.foreach_set('use_smooth',np.ones(len(f),bool))
 mm.calc_loop_triangles()
 tr=np.empty(3*len(mm.loop_triangles),np.int32);mm.loop_triangles.foreach_get('vertices',tr)
 mids.extend([list(colors).index(m)]*len(tr));verts.append(pt);tris.append(tr.reshape(-1,3)+index);index+=len(v);ids.extend([list(parts).index(link)]*len(v))
 o=obj(name,mm,links[link],cols[link])
np.savez_compressed(R/'geometry.npz',v=np.vstack(verts),f=np.vstack(tris),id=ids,pivots=A(list(parts.values()))*scale,names=list(parts),mids=mids,colors=list(colors))
def pose(h=0,l=0):
 links['Tailgate'].rotation_euler[1]=math.radians(h)
 for n in ['Lamp_L','Lamp_R']:links[n].rotation_euler[1]=-math.radians(l)
def export(n,sel=False):
 bpy.ops.export_scene.gltf(filepath=str(out/(n+'.glb')),export_format='GLB',use_selection=sel,export_yup=True,export_animations=False,export_extras=True,export_cameras=False,export_lights=False)
if 'export' in args:
 export('RX7_FD3S_132')
 for name in ['Tailgate','Lamp_L','Lamp_R','Wheel_FL']:
  bpy.ops.object.select_all(action='DESELECT')
  for o in cols[name].objects:o.select_set(True)
  export(name,True)
 pose(cfg['hatch_open_deg'],cfg['lamp_open_deg']);export('RX7_inspection');pose()
stage=coll('09 | Photography')
def point(o,target):
 o.rotation_euler=(Vector(target)-o.location).to_track_quat('-Z','Y').to_euler()
def light(n,p,power,w,h,color):
 l=bpy.data.lights.new(n,'AREA');l.energy=power;l.shape='RECTANGLE';l.size=w;l.size_y=h;l.color=color
 a=obj(n,l,col=stage);a.location=p;point(a,(0,0,.02))
light('Key',(.11,.12,.22),1.24,.21,.061,(1,.945,.865))
light('Strip',(-.125,-.126,.16),.6,.21,.028,(.82,.92,1))
light('Rim',(-.185,.063,.083),.76,.045,.125,(1,.94,.87))
light('Fill',(.14,-.18,.055),.39,.151,.102,(.89,.95,1))
sc.world=bpy.data.worlds.new('Studio environment');sc.world.use_nodes=True
bg=sc.world.node_tree.nodes.get('Background');bg.inputs[0].default_value=(.45,.5,.58,1);bg.inputs[1].default_value=.54
ground=bpy.data.meshes.new('Studio floor');ground.from_pydata([(-3,-3,0),(3,-3,0),(3,3,0),(-3,3,0)],[],[(0,1,2,3)])
ground.materials.append(mat('Slate','535F6B',.055,.48,0));floor=obj('Studio floor',ground,col=stage)
cam=bpy.data.cameras.new('Inspection camera');cam.clip_start=.001;cam.clip_end=10;cam.lens=63
camO=obj('Inspection camera',cam,col=stage);sc.camera=camO
sc.render.engine='CYCLES';sc.cycles.samples=5 if quick else 18;sc.cycles.max_bounces=5;sc.cycles.use_denoising=True
sc.render.resolution_percentage=100;sc.render.image_settings.file_format='PNG';sc.render.image_settings.color_mode='RGB'
sc.view_settings.view_transform='Khronos PBR Neutral';sc.view_settings.look='None'
sc.view_settings.exposure=-.84
def setup(view):
 pose();floor.hide_render=False;cam.type='PERSP';target=(0,0,.018)
 if view=='front':camO.location=(.21,.22,.125)
 if view=='side':camO.location=(.008,.32,.055);cam.type='ORTHO';cam.ortho_scale=.163
 if view=='rear':camO.location=(-.22,.188,.155);target=(0,0,.022)
 if view=='top':camO.location=(0,0,.39);cam.type='ORTHO';cam.ortho_scale=.164
 if view=='base':camO.location=(0,0,-.32);cam.type='ORTHO';cam.ortho_scale=.162;floor.hide_render=True
 if view=='open':camO.location=(-.235,.212,.21);target=(0,0,.022);pose(cfg['hatch_open_deg'],cfg['lamp_open_deg'])
 if view=='lights':camO.location=(.217,-.21,.082);pose(0,cfg['lamp_open_deg'])
 if view=='nose':camO.location=(.248,-.085,.056);target=(.033,0,.017);pose(0,cfg['lamp_open_deg'])
 point(camO,target)
 if view=='top':camO.rotation_euler=(0,0,0)
 if view=='base':camO.rotation_euler=(PI,0,0)
 sc.render.resolution_x=960 if quick else 1920;sc.render.resolution_y=600 if quick else 1200
 sc.render.filepath=str((R/('draft_'+view+'.png')) if quick else (D/'evaluation'/(view+'.png')))
setup('front')
if 'export' in args:
 bpy.ops.object.select_all(action='DESELECT')
 for ar in bpy.context.screen.areas:
  if ar.type=='VIEW_3D':
   s=ar.spaces.active;s.clip_start=.0002;s.clip_end=20;s.overlay.show_overlays=False;s.shading.color_type='MATERIAL';s.region_3d.view_distance=.188;s.region_3d.view_location=(0,0,.018);s.region_3d.view_rotation=camO.rotation_euler.to_quaternion()
 sc.render.filepath='//RX7.png';bpy.ops.wm.save_as_mainfile(filepath=str(out/'RX7.blend'),compress=True)
for view in args:
 if view in ['draft','export']:continue
 setup(view);bpy.ops.render.render(write_still=True)
print('DONE',len(geo),index,flush=True)
