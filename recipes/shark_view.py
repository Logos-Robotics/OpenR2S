"""Cycles view of settled mesh frames, starting from the original studio scene."""
import sys, os, json
from pathlib import Path
import bpy
from mathutils import Vector
import numpy as np

folder, dest, lo, hi = sys.argv[sys.argv.index("--")+1:]
folder, dest = Path(folder), Path(dest)
report = json.loads((folder/"binding.json").read_text())
sc = bpy.context.scene
sc.render.resolution_x, sc.render.resolution_y = 960, 600
sc.render.resolution_percentage = 100
sc.render.fps = report["fps"]
sc.render.image_settings.file_format = "PNG"
sc.render.use_persistent_data = True
sc.cycles.samples = 12
if os.environ.get("CUDA_VISIBLE_DEVICES"):
    prefs=bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type="CUDA"
    prefs.refresh_devices()
    if sum(d.type=="CUDA" for d in prefs.devices)!=1:
        raise RuntimeError("Need one visible CUDA device")
    for d in prefs.devices:
        d.use=d.type=="CUDA"
    sc.cycles.device="GPU"

sc.camera.data.ortho_scale = .696
target = Vector([0,-.012,.122])
sc.camera.location = target + Vector([-.29,-1.,.55])
sc.camera.rotation_euler = (target-sc.camera.location).to_track_quat("-Z","Y").to_euler()
surface=bpy.data.objects["Surface"]
mat=surface.data.materials[0]
mesh=bpy.data.meshes.new("Support display")
yy,xx=np.mgrid[-200:201,-200:201]
xy=np.column_stack((xx.ravel(),yy.ravel()))*.002
# Extend the flat border beyond the field of view.
xy[abs(xy)>.399]*=6
xyz=np.c_[xy,np.zeros(len(xy))].astype("f")
idx=np.arange(len(xyz)).reshape(401,401)[:-1,:-1].ravel()
mesh.from_pydata(xyz,[],np.stack([idx,idx+1,idx+402,idx+401],1))
mesh.materials.append(mat)
mesh.polygons.foreach_set("use_smooth",np.ones(len(idx),dtype=bool))
surface.data=mesh
surface["meaning"]="Interpolated surface for rendering. Solver uses unilateral node springs."
sc["physics"]="Shark gravity release, Genesis corotated FEM; parameters assumed"
sc["input_cache"]=report["input"]

def render(output):
    sc.render.filepath=str(output)
    bpy.ops.render.render(write_still=True)

if int(lo)==0:
    main=bpy.data.objects["Shark"]
    main.rotation_euler[0]=np.pi
    main.location.z=.22
    render(dest/"original.png")
    main.rotation_euler[0]=0.
    main.location.z=0.
for frame in range(int(lo),int(hi)+1):
    with np.load(folder/f"{frame:04d}.npz") as f:
        coords=f["x"]
        xyz[:,2]=f["relief"].ravel()
    start=0
    for key in report["order"]:
        n = report["sizes"][key]
        obj=bpy.data.objects[key]
        if len(obj.data.vertices)!=n:
            raise ValueError(key)
        obj.data.vertices.foreach_set("co",coords[start:start+n].ravel())
        obj.data.update()
        start+=n
    if start!=len(coords):
        raise ValueError("Mesh layout")
    mesh.vertices.foreach_set("co",xyz.ravel())
    mesh.update()
    bpy.context.view_layer.update()
    render(dest/f"{frame:04d}.png")
    if frame==len(report["frames"])-1:
        sc.render.filepath="//settled.png"
        sc.cycles.device="CPU"
        bpy.ops.wm.save_as_mainfile(filepath=str(dest/"settled.blend"),compress=True)
