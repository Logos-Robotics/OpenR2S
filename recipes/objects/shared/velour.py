"""Render-only short pile attached to the deformed panels. Coordinates in metres."""
def plush(m):
 g=bpy.data.node_groups.new('Nap • '+m.name,'GeometryNodeTree')
 for s in ['INPUT','OUTPUT']:g.interface.new_socket(name='Geometry',in_out=s,socket_type='NodeSocketGeometry')
 addnode=g.nodes.new;link=g.links.new
 i=addnode('NodeGroupInput');o=addnode('NodeGroupOutput')
 pts=addnode('GeometryNodeDistributePointsOnFaces');link(i.outputs[0],pts.inputs['Mesh']);pts.inputs['Density'].default_value=720000
 cone=addnode('GeometryNodeMeshCone');cone.inputs['Vertices'].default_value=3
 cone.inputs['Radius Bottom'].default_value=.00024;cone.inputs['Radius Top'].default_value=.000036;cone.inputs['Depth'].default_value=.00142
 lay=addnode('GeometryNodeTransform');lay.inputs['Rotation'].default_value=(.34,.45,0)
 link(cone.outputs['Mesh'],lay.inputs['Geometry'])
 paint=addnode('GeometryNodeSetMaterial');paint.inputs['Material'].default_value=m;link(lay.outputs[0],paint.inputs[0])
 inst=addnode('GeometryNodeInstanceOnPoints')
 rand=addnode('FunctionNodeRandomValue');rand.data_type='FLOAT_VECTOR';rand.inputs[0].default_value=(.66,.63,.54);rand.inputs[1].default_value=(1.22,1.28,1.27)
 link(rand.outputs[0],inst.inputs['Scale']);link(pts.outputs['Points'],inst.inputs['Points']);link(pts.outputs['Rotation'],inst.inputs['Rotation'])
 link(paint.outputs[0],inst.inputs['Instance'])
 join=addnode('GeometryNodeJoinGeometry');link(inst.outputs[0],join.inputs[0]);link(i.outputs[0],join.inputs[0]);link(join.outputs[0],o.inputs[0])
 return g
for m in [blue,white]:
 g=plush(m)
 for obj in assembly.objects:
  if obj.type=='MESH' and obj.data.materials[0]==m and len(obj.data.vertices)>4000:
   mod=obj.modifiers.new('Microfibre','NODES');mod.node_group=g;mod.show_viewport=False
