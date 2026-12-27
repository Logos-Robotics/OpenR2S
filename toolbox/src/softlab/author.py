"""Background Blender 4.5, no scripts in input files. Export evaluated world vertices."""
import sys,json,bpy,bmesh,numpy as np
from pathlib import Path

def author(profile,folder,res=1.):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene=bpy.context.scene
    scene.unit_settings.system='METRIC'
    scene.unit_settings.scale_length=1.
    d=np.array(profile['size_m'])
    cells=np.maximum(4,2*np.round(d/(2*profile['mesh_pitch_m'])*res).astype(int))
    pts=[];faces=[];ids={}
    def key(ijk):
        k=tuple(ijk)
        if k not in ids:
            ids[k]=len(pts)
            pts.append(2*np.asarray(ijk)/cells-1)
        return ids[k]
    for axis in range(3):
        a,b=(axis+1)%3,(axis+2)%3
        for side in (0,1):
            for i in range(cells[a]):
                for j in range(cells[b]):
                    f=[]
                    for u,v in [(0,0),(1,0),(1,1),(0,1)]:
                        ix=[0,0,0];ix[axis]=side*cells[axis];ix[a]=i+u;ix[b]=j+v
                        f.append(key(ix))
                    faces.append(f if side else f[::-1])
    mesh=bpy.data.meshes.new('Editable cage')
    mesh.from_pydata(pts,[],faces)
    mesh.update()
    ob=bpy.data.objects.new('SoftBody',mesh)
    scene.collection.objects.link(ob)
    bpy.context.view_layer.objects.active=ob
    ob.select_set(True)
    # Edit the actual Blender cage. Geometry can be changed before re-export.
    for p in mesh.vertices:
        x,y,z=p.co
        if profile['kind']=='package':
            co=[x*(1-.055*y*y-.03*z*z),y*(1-.034*x*x-.096*z*z),z*(1-.07*x*x-.08*y*y)]
        elif profile['kind']=='cushion':
            co=np.array([x,y,z])/sum(abs(a)**3.5 for a in (x,y,z))**(1/3.5)
        else:raise ValueError('provide an external .blend for a custom shape')
        p.co=np.array(co)*d/2+[0,0,d[2]/2]
    mesh.update()
    ob['asset_id']=profile['id']
    ob['unit']='m'
    m=bpy.data.materials.new('Diagnostic material')
    m.diffuse_color=(.016,.38,.67,1) if profile['kind']=='package' else (.8,.36,.065,1)
    mesh.materials.append(m)
    bpy.ops.wm.save_as_mainfile(filepath=str((folder/'source.blend').resolve()))
    return ob

if __name__=='__main__':
    args=sys.argv[sys.argv.index('--')+1:]
    spec,out=map(Path,args[:2])
    cfg=json.loads(spec.read_text(encoding='utf-8-sig'))
    out.mkdir(parents=True,exist_ok=False)
    if len(args)>2 and args[2]=='external':
        ob=bpy.data.objects[args[3]]
        if ob.type!='MESH':raise ValueError('select a closed mesh')
    else:ob=author(cfg,out,float(args[2]) if len(args)>2 else 1.)
    bpy.context.view_layer.update()
    evaluated=ob.evaluated_get(bpy.context.evaluated_depsgraph_get())
    me=evaluated.to_mesh()
    me.calc_loop_triangles()
    scale=bpy.context.scene.unit_settings.scale_length
    v=np.array([list(evaluated.matrix_world @ p.co) for p in me.vertices])*scale
    f=np.array([t.vertices[:] for t in me.loop_triangles],np.int32)
    np.savez(out/'surface.npz',vertices=v,faces=f)
    (out/'asset.json').write_text(json.dumps(cfg,indent=2))
    (out/'author.json').write_text(json.dumps(dict(version=bpy.app.version_string,source=ob.name,scale=scale,vertices=len(v),faces=len(f))))
    evaluated.to_mesh_clear()
