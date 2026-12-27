import bpy,sys,numpy as np,os,math
from mathutils import Matrix,Vector
from pathlib import Path
args=sys.argv[sys.argv.index('--')+1:]
path=Path(args[0]).resolve()
dest=path.parent/(path.stem+'-release')
dest.mkdir(exist_ok=True)
d=np.load(path); v=d['vertices'];poses=d['poses'];gaps=d['gap'];fx,fy,cx,cy=d['K'];x0,y0,W,H=d['box']
if 'ball' in path.stem:
    start=d['vertices'][0]
    v=v+(start-start.mean(0))*.105
sc=bpy.context.scene
bpy.ops.object.select_all(action='SELECT');bpy.ops.object.delete()
sc.render.engine='CYCLES'
pref=bpy.context.preferences.addons['cycles'].preferences
pref.compute_device_type='CUDA';pref.refresh_devices()
for dev in pref.devices:dev.use=dev.type=='CUDA'

cuda=[d.name for d in pref.devices if d.use and d.type=='CUDA']
if len(cuda)!=1 or not os.environ.get("CUDA_VISIBLE_DEVICES","").startswith("GPU-"):
    raise RuntimeError("Expected one physical CUDA device, got "+repr(cuda))
print("Cycles CUDA",cuda,os.environ["CUDA_VISIBLE_DEVICES"],flush=True)
sc.cycles.device='GPU'
sc.render.use_persistent_data=True
sc.cycles.samples=5
sc.view_settings.exposure=-.83
sc.cycles.max_bounces=3
sc.cycles.diffuse_bounces=2;sc.cycles.glossy_bounces=2
sc.cycles.use_denoising=True
sc.cycles.denoiser='OPENIMAGEDENOISE'
sc.render.use_persistent_data=True
sc.render.resolution_x=800;sc.render.resolution_y=480;sc.render.resolution_percentage=100
sc.render.image_settings.file_format='PNG';sc.render.image_settings.compression=12;sc.render.image_settings.color_mode='RGB'
sc.render.fps=30;sc.render.pixel_aspect_x=1.;sc.render.pixel_aspect_y=fx/fy
sc.view_settings.view_transform='AgX'
sc.view_settings.look='AgX - Medium High Contrast'
sc.world.use_nodes=True
sc.world.node_tree.nodes['Background'].inputs[0].default_value=(.45,.59,1,1)
sc.world.node_tree.nodes['Background'].inputs[1].default_value=.56
bpy.ops.object.camera_add()
camera=bpy.context.object;sc.camera=camera;camera.matrix_world=Matrix(d['cam'])
c=camera.data;c.sensor_fit='HORIZONTAL';c.sensor_width=36.;c.lens=float(36*fx/W)
c.clip_start=.004;c.clip_end=10
c.shift_x=float((W/2-(cx+.5-x0))/W);c.shift_y=float(((cy+.5-y0)-H/2)*fx/fy/W)
def material(name,color,rough=.48,metal=.0,grain=0):
    m=bpy.data.materials.new(name);m.use_nodes=True
    nt=m.node_tree;bs=nt.nodes.get('Principled BSDF')
    bs.inputs['Base Color'].default_value=(*color,1);bs.inputs['Roughness'].default_value=rough
    bs.inputs['Metallic'].default_value=metal
    if grain:
        noise=nt.nodes.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=grain
        noise.inputs['Detail'].default_value=2
        bump=nt.nodes.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.3;bump.inputs['Distance'].default_value=.00024
        nt.links.new(noise.outputs[0],bump.inputs['Height']);nt.links.new(bump.outputs[0],bs.inputs['Normal'])
    return m
white=material('Porcelain',(.7,.77,.84));yellow=material('Amber',(.77,.255,.012),.33);rubber=material('Elastomer',(.006,.012,.026),.66)
blue=material('Blue polyamide',(.011,.16,.46),.34);silver=material('Aluminium',(.46,.56,.67),.31,.78)
table=material('Cool matte work surface',(.315,.445,.65),.4)
seam=material('Seams',(.21,.29,.39))
def cube(name,loc,dim,mat,par=None,r=.001):
    bpy.ops.mesh.primitive_cube_add(size=1)
    o=bpy.context.object;o.name=name
    for vert in o.data.vertices:
        vert.co=[a*b for a,b in zip(vert.co,dim)]
    o.parent=par;o.location=loc;o.data.materials.append(mat)
    if r:
        mod=o.modifiers.new('Rounded edges','BEVEL');mod.width=min(r,min(dim)*.4);mod.segments=3;mod.harden_normals=True
        o.modifiers.new('Weighted normals','WEIGHTED_NORMAL')
    return o
def empty(name,par=None):
    o=bpy.data.objects.new(name,None);sc.collection.objects.link(o);o.parent=par;return o
# Translucent-panel light box approximated by emissive inserts and a polished top.
def emitter(name,color,strength):
    m=material(name,color,.28)
    bs=m.node_tree.nodes.get('Principled BSDF')
    bs.inputs['Emission Color'].default_value=(*color,1);bs.inputs['Emission Strength'].default_value=strength
    return m
panel=emitter('Diffused cool LED',(.50,.68,1.),.6)
lens=material('Camera glass',(.018,.026,.055),.18,.36)
frame=material('Aluminium rails',(.24,.33,.5),.45,.29)
floor=-.019 if 'octopus' in path.stem else -.0122
cube('Floor substrate',(.215,floor-.018,.17),(1.4,.030,1.3),frame,r=0)
for i in range(-3,4):
 for k in range(-2,4):
    x=.211+i*.166;z=.135+k*.166
    cube('Panel',(x,floor-.00155,z),(.1657,.003,.1657),panel,r=.0003)
    cube('Glass support',(x,floor+.00002,z),(.034,.0001,.034),table,r=0)
    marker=cube('Optical port',(x,floor+.00012,z),(.024,.00009,.024),lens,r=0)
    marker.rotation_euler.y=(i%2)*.67
# Broad diffused pools of light around the optical ports
nt=panel.node_tree
geo=nt.nodes.new('ShaderNodeTexCoord')
sep=nt.nodes.new('ShaderNodeVectorMath');sep.operation='DISTANCE'
sep.inputs[1].default_value=(0,0,0)
nt.links.new(geo.outputs['Object'],sep.inputs[0])
ramp=nt.nodes.new('ShaderNodeValToRGB')
ramp.color_ramp.elements[0].position=.012;ramp.color_ramp.elements[0].color=(3.4,4.8,6.2,1.)
ramp.color_ramp.elements[1].position=.073;ramp.color_ramp.elements[1].color=(.16,.22,.34,1.)
ramp.color_ramp.interpolation='EASE'
nt.links.new(sep.outputs['Value'],ramp.inputs[0]);nt.links.new(ramp.outputs[0],nt.nodes.get('Principled BSDF').inputs['Emission Color'])
cube('Enclosure',(.213,.24,.49),(1.5,.55,.007),frame)
for i in range(-3,4):
 for k in range(3):
    x=.211+i*.166;y=.071+k*.166
    cube('Wall tile',(x,y,.484),(.1655,.1655,.004),panel)
    cube('Wall mount',(x,y,.481),(.038,.038,.002),table)
    cube('Lens',(x,y,.479),(.024,.024,.003),lens)
    for dx in [-.07,.07]:cube('Fastener',(x+dx,y-.067,.481),(.0035,.0035,.004),frame)
for x in [-.095,.54]:
    cube('Sidewall',(x,.24,.15),(.006,.53,.70),panel)
    for k in range(5):
        cube('Side rail',(x+(.003 if x<0 else -.003),.24,-.18+k*.165),(.002,.54,.002),frame)
def light(name,pos,energy,size,col):
    bpy.ops.object.light_add(type='AREA',location=pos)
    o=bpy.context.object;o.name=name;o.data.energy=energy;o.data.shape='DISK';o.data.size=size;o.data.color=col
    o.rotation_euler=(Vector((.2,0,.15))-o.location).to_track_quat('-Z','Y').to_euler()
light('Softbox',(-.2,.65,.25),7.5,.46,(1,.94,.88))
light('Fill',(.58,.45,-.15),4.6,.34,(.82,.91,1.))
light('Rim',(.38,.21,.75),4,.25,(.83,.91,1.))
hands=[]
for j in range(poses.shape[1]):
    base=empty('Tracked UMI')
    cube('Handle',(0,-.049,0),(.048,.145,.05),white,base,.009)
    cube('Base',(0,.043,0),(.099,.080,.053),yellow,base,.009)
    cube('Rail',(0,.085,0),(.103,.012,.042),silver,base,.002)
    cube('Inset',(0,.042,-.028),(.068,.048,.006),rubber,base)
    for s in [-1,1]:
        cube('Side plate',(s*.049,.045,0),(.004,.041,.034),white,base)
    jaws=[]
    for s in [-1,1]:
        jaw=empty('Jaw',base);jaws.append(jaw)
        cube('Slider',(s*.012,.102,0),(.024,.036,.032),white,jaw,.002)
        cube('Tactile sensor',(s*.0017,.1705,-.0023),(.0034,.062,.025),rubber,jaw,.0007)
        cube('Finger',(s*.006,.155,-.0023),(.006,.094,.025),blue,jaw)
        cube('Carrier',(s*.014,.128,-.0023),(.015,.035,.024),blue,jaw)
        for h in range(6):
            l=.012-.00155*h
            cube('Rib',(s*(.009+l/2),.144+.009*h,-.0023),(l,.002,.024),blue,jaw,.00035)
        for sign in [-1,1]:
            cube('Bolt',(s*.012,.118,sign*.014),(.006,.006,.002),silver,jaw,.0005)
    hands.append((base,jaws))
pcb=material('Circuit board',(.014,.09,.06),.38,.2)
tape=material('Protective film',(.85,.36,.029),.29)
ink=material('Printed black',(.004,.006,.015),.81)
def marker(anchor,size,seed):
    cube('Reference patch',(0,0,0),(size,size,.0014),white,anchor,.0004)
    cube('Ink',(0,0,.00083),(.86*size,.86*size,.00033),ink,anchor,r=0)
    cells=[(0,0),(1,0),(2,0),(2,1),(2,2),(0,2)] if seed%2 else [(0,2),(1,2),(1,1),(1,0),(2,0)]
    for x,y in cells:
        cube('Registration mark',((x-1)*size*.168,(y-1)*size*.168,.00104),(.168*size,.168*size,.00012),white,anchor,r=0)
for ji,(base,jaws) in enumerate(hands):
    cube('Band',(0,.041,0),(.10,.022,.054),white,base,.003)
    cube('Upper board',(0,.050,.028),(.066,.045,.004),pcb,base,.001)
    for chip in range(4):
        cube('Chip',(-.023+.015*chip,.052,.0306),(.009,.010,.002),ink,base,.00025)
    for side in [-1,1]:
        cube('Tape',(side*.038,.049,0),(.009,.076,.056),tape,base,.0013)
        cube('Guide pin',(side*.026,.085,-.024),(.008,.017,.012),silver,base,.001)
    if 'rope' in path.stem or 'ball' in path.stem:
        cap=empty('Fiducial block',base)
        cap.location=(0,-.018,.060)
        cube('Printed cube',(0,0,0),(.048,.048,.048),white,cap,.0017)
        for axis,ang in ((0,0),(1,1.5708),(1,-1.5708),(0,1.5708)):
            face=empty('Face',cap);face.rotation_euler[axis]=ang
            face.location=face.rotation_euler.to_matrix()@Vector((0,0,.0244))
            marker(face,.047,ji+axis)
        cube('Support',(0,-.018,.028),(.013,.013,.040),rubber,base)
        # Cable from the controller to the tracking module
        curve=bpy.data.curves.new('Loom','CURVE');curve.dimensions='3D';curve.bevel_depth=.00132;curve.bevel_resolution=2
        sp=curve.splines.new('BEZIER');sp.bezier_points.add(3)
        for pt,loc in zip(sp.bezier_points,[(0,.050,.031),(.018,.033,.047),(.025,-.024,.038),(0,-.080,.015)]):
            pt.co=loc;pt.handle_left_type='AUTO';pt.handle_right_type='AUTO'
        wire=bpy.data.objects.new('Wire',curve);sc.collection.objects.link(wire);wire.parent=base;curve.materials.append(rubber)
    for s,jaw in zip([-1,1],jaws):
        for side in [-1,1]:
            plate=empty('Finger registration',jaw);plate.location=(s*.014,.127,side*.0168)
            if side<0:plate.rotation_euler.x=math.pi
            marker(plate,.025,ji+(s>0))
        diagonal=cube('Truss',(s*.015,.168,-.0023),(.0027,.068,.025),blue,jaw,.0005)
        diagonal.rotation_euler.z=s*.219
mesh=bpy.data.meshes.new('Render mesh')
mesh.from_pydata(v[0].tolist(),[],d['faces'].tolist());mesh.update()
obj=bpy.data.objects.new('Deformable body',mesh);sc.collection.objects.link(obj)
col=d['colors'].copy()
if 'rope' in path.stem:
    col=np.clip(col*1.22,.003,1.0)
    pink=(col[:,0]>col[:,1]*1.4)
    green=(col[:,1]>col[:,0]*1.5)
    col[pink]=.52*col[pink]+.48*np.array([.94,.004,.21])
    col[green]=.52*col[green]+.48*np.array([.003,.45,.37])
elif 'octopus' in path.stem:
    # Grey plush with dark stitching. Suppress extreme highlights and edge contamination.
    lum=col@np.array([.28,.58,.14])
    col=np.clip((lum[:,None]*1.48+.012)*np.array([.64,.83,1.08]),.002,.35)
else:
    power=np.clip(np.max(col,axis=1,keepdims=True),.045,.45)
    col=(power*.33+.255)*np.array([.86,.006,.73])
attr=mesh.color_attributes.new(name="Albedo",type='FLOAT_COLOR',domain='POINT')
attr.data.foreach_set('color',np.column_stack((col,np.ones(len(col)))).astype('f').ravel())
body=material('Multi-view albedo',(.6,.6,.6),.72,grain=155)
nt=body.node_tree;shade=nt.nodes.get('Principled BSDF')
shade.inputs['Specular IOR Level'].default_value=.17
node=nt.nodes.new('ShaderNodeVertexColor');node.layer_name="Albedo"
nt.links.new(node.outputs['Color'],shade.inputs['Base Color'])
mesh.materials.append(body)
mesh.polygons.foreach_set('use_smooth',np.ones(len(mesh.polygons),bool))
def update(i):
    mesh.vertices.foreach_set('co',v[i].reshape(-1));mesh.update()
    for j,(base,jaws) in enumerate(hands):
        base.matrix_world=Matrix(poses[i,j])
        half=max(0.,.03546242-.038+(np.clip(gaps[i,j],.04,.112)-.04)*.033/.072)
        for s,jaw in zip([-1,1],jaws):jaw.location.x=s*half
    bpy.context.view_layer.update()
if len(args)>1: frames=[int(i) for i in args[1:]]
else: frames=range(len(v))
for i in frames:
    file=dest/f'{i:04d}.png'
    if file.exists() and len(args)==1:continue
    update(i);sc.render.filepath=str(file)
    bpy.ops.render.render(write_still=True)
print('Rendered',path.stem,len(frames))
