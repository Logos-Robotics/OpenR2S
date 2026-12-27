"""Route -> train parameters on A -> select engine on B1 -> lock -> evaluate B2."""

import argparse, concurrent.futures as cf
from pathlib import Path
import numpy as np
from .io import read, save, seal, verify, sha256_file
from .executor import run, Artifact
from .physical_scene import load
from .deform360 import observation


def graph(out, steps, assets=None):
    save_assets = {k: str(v) for k, v in (assets or {}).items()}
    result = run(steps, out, {k: Artifact(v) for k, v in save_assets.items()})
    save(out / "assets.json", save_assets)
    seal(out)
    return result


def checked_graph(out, steps, assets=None):
    results = graph(out, steps, assets)
    for k, v in results.items():
        if v["state"] != "executed":
            raise ValueError(f"{k}: {v}")
    return results


def shortlist(route, task, profiles):
    options = {}
    for s in route[task]["solvers"]:
        if not s["missing"] and s["detected"]:
            op = s["op"]
            choices = profiles.get(task, {}).get(op, [{}])
            if not isinstance(choices, list) or len(choices) > 8:
                raise ValueError("Use up to eight profiles per engine")
            for i, profile in enumerate(choices):
                if not isinstance(profile, dict) or set(profile) - {
                    "density",
                    "friction",
                    "young",
                    "bend",
                    "grip_s",
                }:
                    raise ValueError("Unknown model parameters")
                options[f"{op}_{i}"] = dict(op=op, params=profile)
    if not options:
        raise ValueError(
            "No eligible professional engine. Check routing results and requested profiles"
        )
    return options


def fit_choices(options, entries, episodes):
    # Exclude failures instead of rewarding incomplete coverage.
    if not episodes:
        raise ValueError("No eligible episodes")
    means = {}
    for name in options:
        rows = [entries[str(e)][name] for e in episodes]
        if all(row.get("status") == "ok" for row in rows):
            means[name] = float(np.mean([row["epe_mm"] for row in rows]))
    if not means:
        raise ValueError("Every professional engine failed. Inspect node status. No fallback.")
    picks = {}
    for name in sorted(means, key=lambda k: (means[k], k)):
        picks.setdefault(options[name]["op"], name)
    return means, list(picks.values())


def trial(root, scene, route, task, tag, option, ref):
    out = root / tag
    inp = dict(task=task, scene={"$data": "scene"}, route={"$data": "route"}, **option["params"])
    steps = [dict(id="solve", op=option["op"], inputs=inp)]
    r = graph(out / "simulation", steps, dict(scene=scene, route=route))["solve"]
    if r["state"] != "executed":
        return dict(status="rejected", detail=r)
    dest = out / "simulation/solve/output"
    return assess(out, dest, ref)


def assess(out, dest, ref):
    steps = [
        dict(
            id="score",
            op="sim_score",
            inputs=dict(
                metric="material_points",
                runs=[{"$data": "result"}],
                observations={"$data": "target"},
            ),
        )
    ]
    result = checked_graph(out / "score", steps, dict(result=dest, target=ref))["score"]
    value = result["value"]["metrics"]["scores"][0]
    return dict(status="ok", **value)


def run_study(data, inputs, out, profiles, jobs):
    out.mkdir(parents=True, exist_ok=False)
    scenes = {}
    for f in sorted(inputs.glob("*/*/scene.json")):
        meta, key = load(f.parent)
        obj, episode = meta["event"].split("/")
        if obj != f.parent.parent.name or episode != f.parent.name:
            raise ValueError("Event mismatch")
        ep = int(episode)
        if meta["split"] != ("A" if ep < 5 else "B1" if ep < 7 else "B2"):
            raise ValueError("Split mismatch")
        scenes.setdefault(obj, {})[ep] = meta
    if not scenes:
        raise ValueError("Empty inventory")
    for obj, events in scenes.items():
        if set(events) != set(range(10)) or len({m["body"] for m in events.values()}) != 1:
            raise ValueError("Expected ten matched episodes of the same body kind")
    need = sorted({"driven_" + m[0]["body"] for m in scenes.values()})
    plan = [dict(id="route", op="sim_route", inputs=dict(needs=need, device="cpu"))]
    routing = checked_graph(out / "routing", plan)["route"]["value"]["metrics"]
    route = out / "routing/route/output"
    options = {
        obj: shortlist(routing, "driven_" + events[0]["body"], profiles)
        for obj, events in scenes.items()
    }
    save(out / "options.json", options)
    save(out / "inventory.json", scenes)
    save(out / "profiles.json", profiles)

    def stage(label, episodes, choices):
        results = {o: {} for o in scenes}
        todo = {}
        with cf.ThreadPoolExecutor(jobs) as pool:
            for obj, events in scenes.items():
                for e in episodes:
                    meta = events[e]
                    if meta["qc"] != "ok":
                        if label == "B2":
                            raise ValueError("Blocked test input " + meta["event"])
                        results[obj][str(e)] = {"excluded": meta["qc"]}
                        continue
                    scene = inputs / obj / str(e)
                    case = out / label / obj / str(e)
                    case.mkdir(parents=True)
                    target = case / "observations.npz"
                    # Engine workers only receive initial.npz and the numeric request.
                    observation(data, scene, target)
                    results[obj][str(e)] = {}
                    for tag in choices[obj]:
                        job = pool.submit(
                            trial,
                            case,
                            scene,
                            route,
                            "driven_" + meta["body"],
                            tag,
                            options[obj][tag],
                            target,
                        )
                        todo[job] = (obj, str(e), tag)
            for job in cf.as_completed(todo):
                obj, e, tag = todo[job]
                results[obj][e][tag] = job.result()
                print(label, obj, e, tag, results[obj][e][tag].get("epe_mm", "REJECT"), flush=True)
        for obj, events in results.items():
            for e, scored in events.items():
                if "excluded" in scored:
                    continue
                case = out / label / obj / e
                eligible = [k for k, v in scored.items() if v.get("status") == "ok"]
                if len(eligible) >= 2 and label != "A":
                    nodes = [
                        dict(
                            id="compare",
                            op="sim_compare",
                            inputs=dict(
                                metric="material_points", runs=[{"$data": k} for k in eligible]
                            ),
                        )
                    ]
                    checked_graph(
                        case / "comparison",
                        nodes,
                        {k: case / k / "simulation/solve/output" for k in eligible},
                    )
        save(out / (label + ".json"), results)
        return results

    a = stage("A", range(5), options)
    best = {}
    train = {}
    for obj in scenes:
        valid = [i for i in range(5) if scenes[obj][i]["qc"] == "ok"]
        train[obj], best[obj] = fit_choices(options[obj], a[obj], valid)
    save(out / "fit.json", dict(errors=train, shortlist=best))
    b = stage("B1", [5, 6], best)
    locks = {}
    for obj in scenes:
        valid = [i for i in [5, 6] if scenes[obj][i]["qc"] == "ok"]
        means, ranking = fit_choices({k: options[obj][k] for k in best[obj]}, b[obj], valid)
        locks[obj] = dict(
            validation=means, champion=ranking[0], candidates={k: options[obj][k] for k in ranking}
        )
    lock = dict(
        policy="B1 champion only. Report all frozen professional controls separately on B2.",
        objects=locks,
        route=sha256_file(route / "manifest.json"),
        worker=sha256_file(Path(__file__).parent / "backends/manipulation.py"),
        inputs={k: sha256_file(out / (k + ".json")) for k in ("A", "B1", "options", "inventory")},
    )
    save(out / "frozen.json", lock)
    token = sha256_file(out / "frozen.json")
    print("FROZEN", token, locks, flush=True)
    for obj, entry in locks.items():
        for k, option in entry["candidates"].items():
            if option != options[obj][k]:
                raise ValueError("Changed frozen profile")
    b2 = stage("B2", [7, 8, 9], {o: list(v["candidates"]) for o, v in locks.items()})
    if sha256_file(out / "frozen.json") != token:
        raise ValueError("Lock changed")
    if sha256_file(Path(__file__).parent / "backends/manipulation.py") != lock["worker"]:
        raise ValueError("Solver changed during study")
    for obj, events in b2.items():
        for e, scored in events.items():
            for k in scored:
                opt = locks[obj]["candidates"][k]
                req = read(out / "B2" / obj / e / k / "simulation/solve/output/request.json")
                if (
                    req["engine"] != opt["op"][4:]
                    or req["worker_sha256"] != lock["worker"]
                    or req["route_sha256"] != lock["route"]
                    or any(req["profile"][name] != v for name, v in opt["params"].items())
                ):
                    raise ValueError("Test differs from validation configuration")
    table = {}
    for obj, v in locks.items():
        controls = {}
        for k in v["candidates"]:
            rows = [b2[obj][str(e)][k] for e in (7, 8, 9)]
            vals = [r.get("epe_mm") for r in rows]
            controls[k] = dict(mm=vals, mean=float(np.mean(vals)) if None not in vals else None)
        table[obj] = dict(champion=v["champion"], controls=controls)
    save(out / "report.json", dict(frozen=token, objects=table))
    seal(out)
    print("COMPLETE", table, flush=True)
    if any(row["controls"][row["champion"]]["mean"] is None for row in table.values()):
        raise RuntimeError("Frozen engine failure. No substitution.")


def study(data, out, objects, profiles, jobs):
    from .deform360 import build
    from .physical_scene import MODELS

    out.mkdir(parents=True, exist_ok=False)
    for label in objects:
        obj, kind = label.split(":")
        if not obj or Path(obj).name != obj or obj in (".", "..") or kind not in MODELS:
            raise ValueError("Use object:strand or object:solid")
        for e in range(10):
            build(data, out / "inputs" / obj / str(e), obj, kind, e)
    run_study(data, out / "inputs", out / "study", profiles, jobs)
    seal(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "inputs", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--jobs", type=int, choices=range(1, 13), default=4)
    p.add_argument("--profiles", type=Path)
    a = p.parse_args()
    run_study(
        a.data.resolve(),
        a.inputs.resolve(),
        a.out.resolve(),
        read(a.profiles) if a.profiles else {},
        a.jobs,
    )
