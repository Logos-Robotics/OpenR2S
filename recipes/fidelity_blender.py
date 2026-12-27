"""Blender worker for trusted local assets. Always invoked with --disable-autoexec."""
import json
from pathlib import Path
import runpy
import subprocess
import sys

import bpy
import numpy as np

root = Path(sys.argv[sys.argv.index("--") + 1])
job = json.loads((root / "job.json").read_text())
frames = job.get("frames", [])


# Stock Blender does not ship SciPy. Evaluate the original PCHIP on the host.
def pchip(x, y):
    def evaluate(t):
        source = ("import json,sys; from scipy.interpolate import PchipInterpolator as P;"
                  "x,y,t=json.load(sys.stdin);print(json.dumps(P(x,y)(t).tolist()))")
        data = json.dumps([np.asarray(z).tolist() for z in (x, y, t)])
        raw = subprocess.check_output([job["python"], "-B", "-c", source], input=data, text=True)
        return np.asarray(json.loads(raw))
    return evaluate


def build_shark():
    here = Path(__file__).resolve().parent / "objects/shared"
    env = runpy.run_path(str(here / "make.py"), init_globals=dict(
        HERE=here, num=4, scene_only=True, PchipInterpolator=pchip, sys=sys))
    return env


def shark():
    env = build_shark()
    knots = np.array([-.10, 0., .125, .25, .375, .50, .625, .75, .875, 1.])
    arrays = {}
    shapes = []
    materials = []
    for obj in env["assembly"].objects:
        if obj.type != "MESH" or obj.hide_render:
            continue
        mesh = obj.data
        xyz = np.empty(len(mesh.vertices) * 3, dtype="f")
        mesh.vertices.foreach_get("co", xyz)
        points = xyz.reshape(-1, 3).astype(float) * 1000
        pos = np.array([env["bend"](obj, points.copy(), q) for q in knots], dtype="f")
        shapes.append((mesh, pos))
        if job["renderer"] == "raster":
            mesh.calc_loop_triangles()
            tri = np.empty(len(mesh.loop_triangles) * 3, dtype="i")
            mesh.loop_triangles.foreach_get("vertices", tri)
            mat = mesh.materials[0]
            kind = 2 if "velour" in mat.name or mat.name in ("Piping", "Felt") else 0
            rgb = np.rint(np.power(mat.diffuse_color[:3], 1/2.2) * 255).tolist()
            key = str(len(materials))
            arrays[key + "p"] = pos
            arrays[key + "f"] = tri.reshape(-1, 3)
            materials.append([kind, rgb])
    fibres = sum(m.name.startswith("Microfibre") and m.show_render
                 for o in env["assembly"].objects for m in o.modifiers)
    if fibres < 6:
        raise RuntimeError("Missing shark pile modifiers")
    if materials:
        np.savez(root / "mesh.npz", **arrays)
        (root / "parts.json").write_text(json.dumps(materials))
    return env, shapes, fibres


def configure(scene):
    if job["device"] == "cpu":
        scene.cycles.device = "CPU"
    else:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "CUDA"
        prefs.refresh_devices()
        if sum(d.type == "CUDA" for d in prefs.devices) != 1:
            raise RuntimeError("Require exactly one visible CUDA device")
        for d in prefs.devices:
            d.use = d.type == "CUDA"
        scene.cycles.device = "GPU"
    scene.render.engine = "CYCLES"
    scene.render.use_persistent_data = True
    scene.cycles.samples = job["samples"]
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.resolution_percentage = 100
    scene.render.resolution_x, scene.render.resolution_y = job["size"]


def main():
    model = job["object"]
    fibres = None
    if model == "shark":
        env, shapes, fibres = shark()
        if job["renderer"] == "raster":
            return
    scene = bpy.context.scene
    configure(scene)
    for i, frame in enumerate(frames):
        scene.frame_set(frame + 1)
        if model == "shark":
            yaw, pitch, target, span = job["cameras"][i]
            a, b = np.deg2rad([yaw, pitch])
            env["look"]([np.sin(a)*np.cos(b), -np.cos(a)*np.cos(b), np.sin(b)], target)
            scene.camera.data.ortho_scale = span / 1000
            k, weight = job["weights"][i]
            for mesh, pos in shapes:
                xyz = pos[k] * (1 - weight) + pos[k+1] * weight
                mesh.vertices.foreach_set("co", (xyz * .001).ravel())
                mesh.update()
        elif not scene.frame_start <= frame + 1 <= scene.frame_end:
            raise ValueError("Requested frame outside animation")
        scene.render.filepath = str(root / f"{frame:04d}.png")
        bpy.ops.render.render(write_still=True)
    (root / "engine.json").write_text(json.dumps(dict(
        engine=scene.render.engine, version=bpy.app.version_string, fibres=fibres,
        samples=scene.cycles.samples, device=scene.cycles.device)))


# Build the original panels and preserve their rest positions in metres.
def export_shark():
    env = build_shark()
    env["main"].rotation_euler = (0, 0, 0)
    env["main"].location = (0, 0, 0)
    bpy.context.view_layer.update()
    objects = [o for o in env["assembly"].objects if o.type == "MESH"]
    fabric = [o.name for o in objects if o.name.startswith((
        "Dorsal panel", "Belly panel", "Dorsal fin", "Caudal fin", "Pectoral fin"))]
    if len(fabric) != 6:
        raise RuntimeError("Expected two body panels and four fins")
    xyz = {}
    for o in objects:
        v = np.empty(len(o.data.vertices)*3, dtype="f")
        o.data.vertices.foreach_get("co", v)
        xyz[o.name] = v.reshape(-1,3)
    np.savez_compressed(root / "visual.npz", **xyz)
    (root / "parts.json").write_text(json.dumps({"fabric":fabric, "voxel_mm":job["voxel_mm"]}))
    bpy.ops.wm.save_as_mainfile(filepath=str(root/"rest.blend"), compress=True)


if job.get("object") == "shark_fabric":
    export_shark()
else:
    main()
