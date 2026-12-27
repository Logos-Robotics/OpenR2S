"""Trusted V6 host entry. No model-supplied file operations or changes to active.json."""
from pathlib import Path
import hashlib, importlib.metadata, math, shutil
import numpy as np
from .model import EXAMPLES, Case, canonical, localize, number, read, require, sha, write


def describe(case, key, ids):
    require(key in case.variants, "unknown variant")
    require(ids and len(ids)==len(set(ids)) and set(ids)<=set(case.ids), "unknown/duplicate/empty clips")
    n,d = case.resolution(key)
    case.vessel.seeds(n,d)
    frames = sum(len(case.tracks[i][0]) for i in ids)
    return dict(variant=key,clips=ids,frames=frames,capacity_ml=case.vessel.ml,
                water_ml=round(case.vessel.ml*case.variants[key]["fill"],9),particles=n,spacing_mm=d*1000,
                mu=case.variants[key]["mu"],world_bytes=frames*n*12,
                steps=max(int(case.tracks[i][2][-1]) for i in ids)+max(1,round(case.hz*case.config["settle_s"])))


def provenance(case, key, ids, backend, version):
    config = dict(case.config,variants={key:case.variants[key]})
    return dict(schema="v6.fluid.run/1", config=config, clips=ids, backend=backend, genesis=version,
                motion_sha256=sha(case.motion_path),
                source={s:sha(Path(__file__).with_name(s)) for s in ("model.py","solver.py","pipeline.py")})


def inspect_clip(case, key, i, path):
    n,d = case.resolution(key)
    ticks = case.tracks[i][2]
    with np.load(path,allow_pickle=False) as data:
        world,motion = data["world"],data["motion"]
        require(world.shape==(len(ticks),n,3) and motion.shape==(len(ticks),3) and
                np.isfinite(world).all() and np.isfinite(motion).all(),"invalid shape or non-finite state")
        require(np.array_equal(data["ticks"],ticks) and np.allclose(case.sample(i,ticks),motion,rtol=0,atol=1e-8),
                "clock or driver mismatch")
        expected = dict(dt=1/case.hz,mu=case.variants[key]["mu"],d=d,rho=case.config["rho"],
                        sigma=case.config["sigma"],S=case.vessel.scale)
        for field,value in expected.items():
            require(math.isclose(float(data[field].item()),value,rel_tol=1e-8),f"wrong {field}")
    xyz = localize(world,motion)
    c = case.vessel.clearance(xyz)
    outside = int(np.count_nonzero(c<0))
    require(not outside,f"{outside} samples outside inner wall")
    return xyz,dict(frames=len(ticks),particles=n,outside=outside,min_mm=float(c.min()),sha256=sha(path))


def verify_run(case, folder):
    r = read(folder/"receipt.json")
    require(r["state"]=="executed","incomplete run")
    meta = r["inputs"]
    key, = meta["config"]["variants"]
    ids = meta["clips"]
    require(key in case.variants and ids and set(ids)<=set(case.ids) and len(set(ids))==len(ids),"run not in case")
    require(meta==provenance(case,key,ids,meta["backend"],meta["genesis"]) and
            r["key"]==hashlib.sha256(canonical(meta)).hexdigest(),"stale source, configuration or motion")
    for name,h in r["geometry"].items():
        require(name in ("seal.urdf","inner_wall.obj") and sha(folder/name)==h, "collider checksum changed")
    require(len(r["geometry"])==2,"missing collider")
    for i in ids:
        _,observed = inspect_clip(case,key,i,folder/f"clip{i}.npz")
        stored = r["outputs"][str(i)]
        require(observed["sha256"]==stored["sha256"] and observed["frames"]==stored["frames"]
                and observed["particles"]==stored["particles"] and stored["outside"]==0, "changed particle output")
    require(describe(case,key,ids)==r["plan"] and read(folder/"inputs.json")==meta, "different plan or inputs")
    return r


def run(case, key, ids, folder, backend):
    from .solver import solve
    info = describe(case,key,ids)
    if folder.exists():
        r = verify_run(case,folder)
        require(r["plan"]==info and r["inputs"]["backend"]==backend, "different run, choose a new directory")
        try:
            version = importlib.metadata.version("genesis-world")
        except importlib.metadata.PackageNotFoundError:
            version = None
        require(version is None or version==r["inputs"]["genesis"],"Genesis version changed")
        return dict(state="cache_hit",plan=info,key=r["key"])
    version = importlib.metadata.version("genesis-world")
    require(version=="1.6.0", "tested release requires Genesis 1.6.0")
    meta = provenance(case,key,ids,backend,version)
    folder.mkdir(parents=True,exist_ok=False)
    try:
        peak = max(len(case.tracks[i][0]) for i in ids)*len(ids)*info["particles"]*12
        require(peak<=1024**3 and shutil.disk_usage(folder).free > info["world_bytes"]*2+128*1024**2,
                "split batch or free space before solve")
        write(folder/"inputs.json",meta)
        engine = solve(case,key,ids,folder,backend,version)
        results = {str(i):inspect_clip(case,key,i,folder/f"clip{i}.npz")[1] for i in ids}
        require(meta==provenance(Case(case.path),key,ids,backend,version),"case changed during run")
        receipt = dict(state="executed",key=hashlib.sha256(canonical(meta)).hexdigest(),inputs=meta,
                       plan=info,engine=engine,outputs=results,
                       geometry={name:sha(folder/name) for name in ("inner_wall.obj","seal.urdf")})
        canonical(receipt)
        write(folder/"receipt.json",receipt)
        return dict(state="executed",plan=info,key=receipt["key"])
    except Exception as exc:
        write(folder/"failure.json",dict(state="error",reason=str(exc)[:800]))
        raise


def gauge(case, local, rows, legacy=False):
    # In the rectified front plane, x points right and y is the bottle axis from the outer bottom.
    v = case.vessel
    require(isinstance(rows,list) and len(rows)>0,"missing liquid observations")
    errors,weights,indices = [],[],set()
    for frame,axis,t,truth,w in rows:
        require(type(frame) is int and 0<=frame<len(local) and axis in ("x","y") and
                all(number(a) for a in (t,truth,w)) and 0<w<=1,"invalid observation")
        x,y = local[frame][:,[0,2]].T/v.unit
        y += v.pivot+v.base
        band = y[abs(x-t)<4] if axis=="y" else x[abs(y-t)<5]
        if len(band)>5:
            pred = np.percentile(band,98 if axis=="y" else 2)
        elif legacy:
            # Preserve round 06's empty-band rule only in the archived benchmark.
            pred = 6. if axis=="y" else (23. if t>140 else 31.)
        else:
            raise ValueError(f"needs_evidence: sparse particle support at frame {frame}")
        errors.append(abs(float(pred)-truth))
        weights.append(w)
        indices.add(frame)
    return dict(mae_pct=float(np.average(errors,weights=weights)*100/v.height),observations=len(rows),
                frames=len(indices))


def labels_for(case, path):
    labels = read(path)["labels"]
    require(labels and set(labels)=={str(i) for i in case.split["fit"]},
            "require exactly the fit IDs, without model or held-out labels")
    return labels


def summarize(scores):
    require(len(scores)>=2,"at least two candidate variants are required")
    means = {name:float(np.mean([r["mae_pct"] for r in by_id.values()])) for name,by_id in scores.items()}
    return dict(metric="equal clip mean of weighted gauge MAE / height (%)",scope="fit only",
                best_on_fit=min(means,key=means.get),mean_mae_pct=means,per_clip=scores,
                active_updated=False)


def compare(case, folders, label_file):
    labels = labels_for(case,label_file)
    scores,receipts = {},{}
    runtime = set()
    for folder in folders:
        r = verify_run(case,folder)
        runtime.add((r["inputs"]["backend"],r["inputs"]["genesis"],tuple(r["plan"]["clips"])))
        key = r["plan"]["variant"]
        require(key not in scores and set(case.split["fit"])<=set(r["plan"]["clips"]),
                "use one complete run per variant with the same fit split")
        require(not set(case.split["holdout"]).intersection(r["plan"]["clips"]), "keep holdout separate from fitting")
        receipts[key] = sha(folder/"receipt.json")
        scores[key] = {}
        for i in case.split["fit"]:
            xyz,_ = inspect_clip(case,key,i,folder/f"clip{i}.npz")
            scores[key][str(i)] = gauge(case,xyz,labels[str(i)])
    require(len(runtime)==1,"compare equal backend, version and clip list")
    return dict(summarize(scores),receipts=receipts,labels_sha256=sha(label_file))


def archived_path(root, key, i):
    name = f"{key}{i}.npz"
    path = root/name
    if not path.is_file() and key!="low":
        path = root/("paired" if key=="visc" else "check")/name
    return path


def archive(root, final_only=False):
    case = Case("pet596")
    example = EXAMPLES/"pet596"
    pins = {name:h for h,name in (row.split() for row in (example/"archive.sha256").read_text().splitlines())}
    require(sha(case.motion_path)==pins["actions.npz"]==sha(root/"actions.npz"),"different archive actions")
    require(sha(example/"gauges.json")=="3d81ab0acf6652c2f599b243607ad0bd2cfe36665b6f9be6674b78db4838d99c",
            "changed archived gauges")
    labels = labels_for(case,example/"gauges.json")
    scores,checked = {},{}
    for key in (["fit"] if final_only else case.variants):
        scores[key],checked[key] = {},{}
        ids = case.ids if key in ("fit","low") else case.split["fit"]
        for i in ids:
            path = archived_path(root,key,i)
            require(sha(path)==pins[path.name],"changed archived output")
            xyz,info = inspect_clip(case,key,i,path)
            checked[key][str(i)] = info
            if i in case.split["fit"]:
                scores[key][str(i)] = gauge(case,xyz,labels[str(i)],legacy=True)
    result = summarize(scores) if not final_only else dict(scope="fit only",per_clip=scores)
    return dict(result, state="verified", source="V6 round 06 archive", checks=checked,
                samples=sum(len(r) for r in checked.values()),
                final_frames=sum(r["frames"] for r in checked["fit"].values()),
                outside=sum(row["outside"] for run in checked.values() for row in run.values()))
