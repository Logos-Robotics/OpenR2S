"""JSON interface to the reusable V2 reconstruction capabilities."""
import argparse
from contextlib import redirect_stdout
import io
from pathlib import Path
import sys

import numpy as np

from r2s_core.contracts import need, read, fields, save, seal, verify, digest, encode, sha

from r2s_fragments import FUNCTIONS, build_op
from r2s_expansion import EXPANSION
from r2s_visual_identification import VISUAL_OPS

SCHEMA = "r2s/1"
HZ = 1000
PROVENANCE = {"measured", "candidate", "assumed", "synthetic"}


def finite_array(x, shape, label):
    a = np.asarray(x, dtype=float)
    need(a.shape == shape and np.isfinite(a).all(), f"invalid {label}, expected {shape}")
    return a


def scalar(x, lo, hi, label):
    need(type(x) in (int, float) and np.isfinite(x) and lo <= x <= hi, f"invalid {label}, range [{lo}, {hi}]")
    return float(x)


def source_names(*names):
    base = Path(__file__).resolve().parents[1]
    return {name: digest(base / name) for name in ("tools/rigid_toolbox.py", *names)}


def properties(q):
    fields(q, ["object_id", "surface_id", "mass_kg", "friction", "source"])
    for k in ("object_id", "surface_id"):
        need(isinstance(q[k], str) and q[k].strip(), f"missing {k}")
    for k, a, b in (("mass_kg", .001, 20), ("friction", .01, 2)):
        q[k] = scalar(q[k], a, b, k)
    fields(q["source"], ["mass_kg", "friction"])
    for o in q["source"].values():
        fields(o, ["kind", "evidence"])
        need(isinstance(o["kind"], str) and o["kind"] in PROVENANCE and
             isinstance(o["evidence"], str) and o["evidence"].strip(), "missing property provenance")
    return q


def checked_views(directory):
    path = directory / "views.json"
    views = read(path)
    need(isinstance(views, list) and views, "missing views")
    files = {path.name: digest(path)}
    for v in views:
        fields(v, ["trial_id", "phase", "metric", "image", "ids", "P", "xy"])
        need(v["trial_id"] in ("R01", "R02", "R03", "R04", "R05"), "expected an R view")
        need(v["phase"] == "pre_contact" and v["metric"] is True, "need a calibrated pre-contact view")
        ids = v["ids"]
        need(isinstance(ids, list) and len(ids) >= 4 and all(type(i) is int and 0 <= i < 8 for i in ids)
             and len(set(ids)) == len(ids), "need at least four distinct labelled corners")
        p = finite_array(v["P"], (3, 4), "camera projection")
        need(np.linalg.matrix_rank(p[:, :3]) == 3, "singular camera projection")
        finite_array(v["xy"], (len(ids), 2), "corner pixels")
        name = Path(v["image"])
        im = (directory / name).resolve()
        need(not name.is_absolute() and im.is_relative_to(directory) and im.is_file(), "image outside input or missing")
        files[name.as_posix()] = digest(im)
    return files


def xml_for(dims, p):
    half = " ".join(format(x/2, ".12g") for x in dims)
    z = format(dims[2]/2, ".12g")
    f = format(p["friction"], ".12g")
    m = format(p["mass_kg"], ".12g")
    return f"""<mujoco model="r2s_metric_box">
  <option timestep="0.001" gravity="0 0 -9.80665"/>
  <worldbody>
    <geom name="table" type="plane" size="0 0 0.05" friction="{f} 0.001 0.0001" rgba=".45 .43 .40 1"/>
    <body name="box" pos="0 0 {z}">
      <freejoint/>
      <geom name="collision_box" type="box" size="{half}" mass="{m}" friction="{f} 0.001 0.0001" rgba=".24 .55 .70 1"/>
    </body>
  </worldbody>
</mujoco>
"""


def box_build(views, spec, dest):
    from ego2sim import appearance
    import mujoco

    src = Path(views).resolve()
    dst = Path(dest).resolve()
    need(not dst.is_relative_to(src), "output must be outside the input views")
    source = checked_views(src)
    spec_hash = digest(spec)
    p = properties(read(spec))
    dst.mkdir(parents=True, exist_ok=False)
    result = appearance.reconstruct(src, dst / "visual")
    need(source == checked_views(src) and spec_hash == digest(spec), "input changed during build")
    dims = np.asarray(result["dim_m"])
    xml = xml_for(dims, p)
    m = mujoco.MjModel.from_xml_string(xml)
    need(m.nq == 7 and m.ngeom == 2 and np.isclose(m.body_mass[1], p["mass_kg"]), "invalid MJCF")
    (dst / "scene.xml").write_text(xml, encoding="utf-8")
    meta = dict(kind="rigid_box", dim_m=dims, mass_kg=p["mass_kg"], friction=p["friction"],
                source=p["source"], object_id=p["object_id"], surface_id=p["surface_id"],
                inertia_kg_m2=m.body_inertia[1], com="cuboid center assumed",
                reprojection_rmse_px=result["reprojection_rmse_px"], unknown_faces=result["unknown"],
                scope="annotated metric cuboid; simplified isotropic sliding contact")
    save(dst / "asset.json", meta)
    anchor = seal(dst, dict(kind="rigid_box", views=source, spec=spec_hash,
                            code=source_names("src/ego2sim/appearance.py")))
    return dict(dest=dst, anchor=anchor, scene=dst / "scene.xml", visual=dst / "visual/appearance.glb", **meta)


def identify_slide(source, dest):
    from interaction.inverse import fit_si
    doc = read(source)
    fields(doc, ["axis", "calibrated_si", "train"])
    need(doc["axis"] in ("slide", "yaw") and doc["calibrated_si"] is True and
         isinstance(doc["train"], dict), "need calibrated slide or fixed-axis yaw records")
    for r in doc["train"].values():
        fields(r, ["dt_s", "velocity", "effort"])
    a = fit_si(source, dest)
    meta = read(Path(dest) / "si.json")
    return dict(dest=dest, anchor=a, fit=meta, material_writeback=False)


def box_rollout(asset, asset_anchor, control, dest):
    import mujoco

    asset, dest = Path(asset).resolve(), Path(dest).resolve()
    need(not dest.is_relative_to(asset), "output must be outside the sealed asset")
    need(verify(asset, asset_anchor)["kind"] == "rigid_box", "wrong asset type")
    control_hash = digest(control)
    q = read(control)
    fields(q, ["initial_xy_m", "initial_yaw_rad", "segments"])
    xy = finite_array(q["initial_xy_m"], (2,), "initial XY")
    yaw = scalar(q["initial_yaw_rad"], -2*np.pi, 2*np.pi, "initial yaw")
    meta = read(asset / "asset.json")
    dim = np.array(meta["dim_m"])
    segments = q["segments"]
    need(isinstance(segments, list) and 1 <= len(segments) <= 100, "need force segments")
    jobs = []
    for s in segments:
        fields(s, ["duration_s", "force_xy_n", "point_body_m"])
        n = round(HZ * scalar(s["duration_s"], .001, 10, "duration"))
        need(abs(n/HZ-s["duration_s"]) < 1e-9, "duration must align to the 1 ms step")
        f = finite_array(s["force_xy_n"], (2,), "force")
        p = finite_array(s["point_body_m"], (3,), "body point")
        need(np.max(abs(p)-dim/2) <= 1e-6 and np.linalg.norm(f) <= 50, "point outside box or excessive force")
        jobs.append((n, np.r_[f, 0.], p))
    need(9 <= sum(n for n, *_ in jobs) <= 10000, "need 9–10000 simulation steps")
    m = mujoco.MjModel.from_xml_path(str(asset / "scene.xml"))
    d = mujoco.MjData(m)
    d.qpos[:] = [*xy, dim[2]/2, np.cos(yaw/2), 0., 0., np.sin(yaw/2)]
    mujoco.mj_forward(m, d)
    trace = [[d.time, *d.qpos, *d.qvel]]
    max_depth, contact_steps = 0., 0
    for n, force, point in jobs:
        for _ in range(n):
            r = d.xmat[1].reshape(3, 3) @ point
            d.xfrc_applied[1] = [*force, *np.cross(r, force)]
            mujoco.mj_step(m, d)
            mujoco.mj_kinematics(m, d)
            trace.append([d.time, *d.qpos, *d.qvel])
            if d.ncon:
                contact_steps += 1
                max_depth = max(max_depth, max(-x.dist for x in d.contact))
    trace = np.asarray(trace)
    clock = np.arange(len(trace)) / HZ
    need(np.isfinite(trace).all() and np.allclose(trace[:,0], clock, rtol=0, atol=1e-10), "bad solver trace")
    trace[:,0] = clock
    need(max_depth < .003 and contact_steps > 0, "unstable simulation or missing table contact")
    need(control_hash == digest(control), "control changed during simulation")
    dest.mkdir(parents=True, exist_ok=False)
    np.save(dest / "trace.npy", trace, allow_pickle=False)
    summary = dict(scope="known world force and body-frame contact point; no robot or future object reference",
                   fields="time_s x_m y_m z_m qw qx qy qz vx vy vz wx wy wz".split(),
                   samples=len(trace), displacement_xy_m=trace[-1,1:3]-trace[0,1:3],
                   contact_steps=contact_steps, max_penetration_m=max_depth, box_length_m=dim[0])
    save(dest / "trajectory.json", summary)
    a = seal(dest, dict(kind="rigid_rollout", asset=asset_anchor, control=control_hash,
                        engine=mujoco.__version__, code=source_names()))
    return dict(dest=dest, anchor=a, **summary)


def box_score(prediction, prediction_anchor, reference, dest):
    from interaction.trends import assess
    root, dest = Path(prediction).resolve(), Path(dest).resolve()
    need(not dest.is_relative_to(root), "output must be outside the frozen prediction")
    need(verify(root, prediction_anchor)["kind"] == "rigid_rollout", "wrong prediction type")
    reference_hash = digest(reference)
    q = read(reference)
    fields(q, ["time_s", "xy_m", "evidence"],["tilt_deg"])
    need(isinstance(q["evidence"], str) and q["evidence"].strip(), "reference evidence required")
    t = np.asarray(q["time_s"], dtype=float)
    need(t.ndim == 1 and len(t) >= 9 and np.isfinite(t).all(), "reference times required")
    xy = finite_array(q["xy_m"], (len(t), 2), "reference world XY")
    trace = np.load(root / "trace.npy", allow_pickle=False)
    dt = np.diff(t)
    need(abs(t[0]) <= 1e-9 and t[-1] <= trace[-1,0]+1e-9 and np.all(dt > 0) and
         np.allclose(dt, dt[0], rtol=1e-5, atol=1e-9), "need a uniform reference clock from zero within prediction")
    est = np.stack([np.interp(t, trace[:,0], trace[:,i]) for i in (1,2)], axis=1)
    e = np.linalg.norm(est-xy, axis=1)
    still = np.linalg.norm(xy[0]-xy, axis=1)
    length = read(root / "trajectory.json")["box_length_m"]
    req=dict(action="push",reference=(xy-xy[0])/length, simulated=(est-est[0])/length)
    cosine=1-2*(trace[:,5]**2+trace[:,6]**2)
    tilt=np.degrees(np.arccos(np.clip(cosine,-1.,1.)))
    if "tilt_deg" in q:
        need(len(q["tilt_deg"])==len(t),"angle clock")
        req.update(reference_tilt_deg=q["tilt_deg"],simulated_tilt_deg=np.interp(t,trace[:,0],tilt))
    trend=assess(req)
    if "tilt_deg" not in q and np.max(tilt[trace[:,0]<=t[-1]])>=15:
        trend=dict(status="unknown",reason="simulated tipping requires reference posture",planar=trend)

    need(reference_hash == digest(reference), "reference changed during scoring")
    report = dict(prediction=prediction_anchor, reference=reference_hash, evidence=q["evidence"],
                  source=source_names("src/interaction/trends.py"), trend=trend, samples=len(t),
                  acceptance=trend["status"],position_weight=0,diagnostics_only=["ade_m","fde_m","static_ade_m","static_fde_m"],
                  ade_m=e.mean(), fde_m=e[-1], static_ade_m=still.mean(), static_fde_m=still[-1])
    return dict(dest=dest, digest=save(dest, report), **report)


from interaction import semantics, response_fit
OPS = dict(semantic_prepare=semantics.prepare, semantic_build=semantics.build, response_rank=response_fit.run,
           box_build=box_build, identify_slide=identify_slide, box_rollout=box_rollout, box_score=box_score)
OPS.update({k: build_op(k) for k in FUNCTIONS})
OPS.update({k: build_op(k, f) for k, f in EXPANSION.items()})
VISUAL_SOURCES = ("r2s_visual_identification.py", "r2s_visual_observations.py", "r2s_visual_inverse.py",
                  "r2s_visual_media.py", "r2s_visual_models.py", "r2s_geometry_tools.py", "r2s_physics_tools.py")
OPS.update({k: build_op(k, f, VISUAL_SOURCES) for k, f in VISUAL_OPS.items()})
DOCS = Path(__file__).resolve().parents[1] / "docs"


def catalog():
    from inspect import signature

    obj = read(DOCS / "toolbox_capabilities.json")
    need(obj["schema"] == SCHEMA and obj["operations"].keys() == OPS.keys(),
         "toolbox catalog and dispatcher disagree")
    for name, op in OPS.items():
        entry = obj["operations"][name]
        need(entry["args"] == list(signature(op).parameters) and entry["group"] in obj["groups"],
             f"toolbox catalog mismatch for {name}")
    return obj


def dispatch(job):
    from inspect import signature
    fields(job, ["schema", "op", "args"])
    op = job["op"]
    need(job["schema"] == SCHEMA and isinstance(op, str) and op in OPS, "unknown toolbox op")
    args = job["args"]
    fields(args, signature(OPS[op]).parameters)
    need(all(isinstance(v, str) and v.strip() for v in args.values()), "all arguments are nonempty paths or digests")
    with redirect_stdout(io.StringIO()):
        result = OPS[op](**args)
    return dict(status="ok", op=op, schema=SCHEMA, request_sha256=sha(encode(job)), result=result)


def main():
    parser = argparse.ArgumentParser(prog="python -m rigid_toolbox")
    parser.add_argument("job", help="list, describe OP, or a JSON request file")
    parser.add_argument("op", nargs="?")
    a = parser.parse_args()
    try:
        need((a.job == "describe") == (a.op is not None), "usage: describe OP or one job argument")
        if a.job == "list":
            obj = catalog()
        elif a.job == "describe":
            obj = catalog()["operations"][a.op]
        else:
            obj = dispatch(read(a.job))
        print(encode(obj).decode())
        return 0
    except (ValueError, TypeError, KeyError, OSError, RuntimeError, ImportError) as exc:
        print(encode(dict(status="error", reason=str(exc), error_type=type(exc).__name__)).decode())
        return 2


if __name__ == "__main__":
    sys.exit(main())
