"""V6 multibody asset compiler. SI output. Generate parametric rest mesh then independently bake the drive."""
if not globals().get('scene_only'):
 from batch import *
 os.environ['BLENDER_USER_RESOURCES']=str(R/'blender')

import bpy,numpy as np
from mathutils import Vector
from math import pi,cos,sin,exp,sqrt
if not globals().get('scene_only'):
 from scipy.interpolate import CubicSpline,PchipInterpolator
sceneid=['','','Water','Tissue','Shark'][num]
bpy.ops.wm.read_factory_settings(use_empty=True)
sc=bpy.context.scene;sc.unit_settings.system='METRIC';sc.unit_settings.length_unit='MILLIMETERS';sc.render.fps=30
assembly=bpy.data.collections.new('01 | '+sceneid);sc.collection.children.link(assembly)
stage=bpy.data.collections.new('02 | Studio');sc.collection.children.link(stage)
def add(name,data=None,parent=None,co=assembly):
 o=bpy.data.objects.new(name,data);co.objects.link(o)
 if parent:o.parent=parent
 return o
main=add(sceneid);main.empty_display_size=.012
lin=np.linspace
def rgb(code):return tuple((x/255)**2.2 for x in bytes.fromhex(code))+(1.,)
def mat(n,c,r=.42,metal=0,trans=0,ior=1.45,coat=0,fuzz=False,tex=None,bump=0):
 m=bpy.data.materials.new(n);m.use_nodes=True;nodes=m.node_tree.nodes;ln=m.node_tree.links
 p=nodes.get('Principled BSDF');m.diffuse_color=rgb(c)
 for label,val in [('Base Color',rgb(c)),('Roughness',r),('Metallic',metal),('Transmission Weight',trans),('IOR',ior),('Coat Weight',coat),('Coat Roughness',.19)]:p.inputs[label].default_value=val
 if tex:
  node=nodes.new('ShaderNodeTexImage');im=bpy.data.images.load(str(A/tex));im.pack();node.image=im;ln.new(node.outputs['Color'],p.inputs['Base Color'])
 if fuzz:p.inputs['Sheen Weight'].default_value=.64;p.inputs['Sheen Roughness'].default_value=.8
 if bump or fuzz:
  t=nodes.new('ShaderNodeTexCoord');no=nodes.new('ShaderNodeTexNoise');no.inputs['Scale'].default_value=2200 if fuzz else bump;no.inputs['Detail'].default_value=2.6
  ln.new(t.outputs['Object'],no.inputs['Vector']);bm=nodes.new('ShaderNodeBump')
  bm.inputs['Strength'].default_value=.52 if fuzz else .22;bm.inputs['Distance'].default_value=.00039 if fuzz else .00008
  ln.new(no.outputs[0],bm.inputs['Height']);ln.new(bm.outputs[0],p.inputs['Normal'])
 return m
def mesh(n,m,points,faces,uv=None,parent=main,smooth=True,co=assembly):
 d=bpy.data.meshes.new(n);d.from_pydata(np.array(points)*.001,[],faces);d.update()
 if m:d.materials.append(m)
 d.polygons.foreach_set('use_smooth',np.full(len(faces),smooth,dtype=bool))
 if uv is not None:
  l=d.uv_layers.new(name='UVMap');ids=np.empty(len(d.loops),np.int32);d.loops.foreach_get('vertex_index',ids)
  l.data.foreach_set('uv',np.array(uv,dtype=np.float32)[ids].ravel())
 return add(n,d,parent,co)
def patch(n,m,arr,flip=False,uv=None,parent=main):
 a=np.asarray(arr);h,w=a.shape[:2];ii=np.arange(h*w).reshape(h,w)[:-1,:-1].ravel()
 f=np.stack([ii,ii+1,ii+w+1,ii+w],1)
 if flip:f=f[:,::-1]
 if uv is True:
  y,x=np.mgrid[0:h,0:w];uv=np.stack([x/(w-1),y/(h-1)],-1)
 return mesh(n,m,a.reshape(-1,3),f,None if uv is None else np.array(uv).reshape(-1,2),parent)
def ball(n,m,c,r,N=40,K=22,parent=main):
 a,b=np.meshgrid(lin(0,2*pi,N+1),lin(-pi/2+.0001,pi/2-.0001,K))
 return patch(n,m,np.stack([np.cos(a)*np.cos(b),np.sin(a)*np.cos(b),np.sin(b)],-1)*r+c,parent=parent,uv=True)
def revolve(n,m,rz,parent=main,N=144,uv=None):
 x=np.array(rz);a=np.linspace(-pi,pi,N+1)
 return patch(n,m,np.stack((x[:,0:1]*np.sin(a),-x[:,0:1]*np.cos(a),x[:,1:2]+0*a),-1),parent=parent,uv=uv)
def tube(n,m,path,r,K=8,parent=main):
 xyz=np.array(path);t=np.gradient(xyz,axis=0);t/=np.maximum(np.linalg.norm(t,axis=1,keepdims=True),1e-10)
 v=np.eye(3)[np.argmin(abs(t[0]))];aa=[]
 for q in t:
  v=v-q*(v@q);v/=max(np.linalg.norm(v),1e-10);aa.append(v)
 u=np.array(aa);v=np.cross(t,u);ang=lin(0,2*pi,K+1)[None,:,None]
 return patch(n,m,xyz[:,None,:]+r*(u[:,None,:]*np.cos(ang)+v[:,None,:]*np.sin(ang)),parent=parent)
def spline(p,n=70):return CubicSpline(lin(0,1,len(p)),p)(lin(0,1,n))
def save_glb(name,anim=False):
 bpy.ops.object.select_all(action='DESELECT')
 for o in assembly.objects:
  if not o.hide_render:o.select_set(True)
 bpy.ops.export_scene.gltf(filepath=str(A/(name+'.glb')),use_selection=True,export_format='GLB',export_yup=True,export_animations=anim,export_animation_mode='SCENE',export_force_sampling=True,export_extras=True)
def aim(o,to):o.rotation_euler=(Vector(to)-o.location).to_track_quat('-Z','Y').to_euler()
def studio(target,width,view,ratio,back='82909C'):
 global camera
 scale=width*.001
 camera=add('Camera',bpy.data.cameras.new('Lens'),co=stage);sc.camera=camera;camera.data.clip_start=.0001;camera.data.clip_end=15
 camera.data.type='ORTHO';camera.data.ortho_scale=scale
 def setview(view,target):
  v=Vector(target)*.001;camera.location=v+Vector(view).normalized()*scale*2;aim(camera,v)
 setview(view,target)
 for i,(x,y,z,p,w,h) in enumerate([(-.65,-.65,1.3,17,.75,.82),(.78,-.47,.62,8,.21,.83),(.2,.96,1.12,20,.75,.65),(-.65,.1,.2,4,.13,.86)]):
  l=bpy.data.lights.new('Softbox','AREA');l.energy=p*scale*scale;l.shape='RECTANGLE';l.size=w*scale;l.size_y=h*scale
  a=add('Light',l,co=stage);a.location=Vector(target)*.001+Vector((x,y,z))*scale;aim(a,Vector(target)*.001)
 floor=mesh('Surface',mat('Floor',back,.54),[(-4000,-4000,0),(4000,-4000,0),(4000,4000,0),(-4000,4000,0)],[(0,1,2,3)],parent=None,co=stage)
 sc.world=bpy.data.worlds.new('World');sc.world.use_nodes=True;bg=sc.world.node_tree.nodes.get('Background');bg.inputs[0].default_value=(.56,.60,.65,1);bg.inputs[1].default_value=.6
 sc.render.engine='CYCLES';sc.cycles.samples=20 if num==2 else 12;sc.cycles.max_bounces=13;sc.cycles.transmission_bounces=11;sc.cycles.use_denoising=True
 sc.render.threads_mode='FIXED';sc.render.threads=8;sc.view_settings.view_transform='Khronos PBR Neutral';sc.view_settings.exposure=-.46
 sc.render.resolution_x=round(1560*min(1,ratio));sc.render.resolution_y=round(1560*min(1,1/ratio));sc.render.resolution_percentage=100
 sc.render.image_settings.file_format='PNG';sc.render.image_settings.color_mode='RGB'
 for ar in bpy.context.screen.areas:
  if ar.type=='VIEW_3D':
   s=ar.spaces.active;s.clip_start=.0005;s.clip_end=20;s.overlay.show_overlays=False;s.shading.color_type='TEXTURE';s.region_3d.view_distance=scale*1.2;s.region_3d.view_location=Vector(target)*.001;s.region_3d.view_rotation=camera.rotation_euler.to_quaternion()
 return setview
def render(name,quick=False):
 sc.render.resolution_percentage=56 if quick else 100
 n=sc.cycles.samples
 if quick:sc.cycles.samples=5
 sc.render.filepath=str((R if quick else E)/(name+'.png'));bpy.ops.render.render(write_still=True);sc.cycles.samples=n
def save(name):
 sc.render.filepath='//'+name+'_';bpy.ops.object.select_all(action='DESELECT')
 bpy.ops.wm.save_as_mainfile(filepath=str(A/(name+'.blend')),compress=True)
quick='draft' in sys.argv
if __name__=='__main__' or globals().get('scene_only'):
 exec(compile((HERE/('asset%d.py'%num)).read_text(encoding='utf8'),'asset%d.py'%num,'exec'))
