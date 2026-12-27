"""Explicit, task-independent experiment rounds with immutable validation and manual selection."""

import argparse, hashlib, json, math, statistics
from pathlib import Path
from .io import read, save, verify, seal, sha256_file
from .registry import build, NAME
from .executor import Artifact, run, resolve
from .preflight import check


def token(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def implementation():
    root = Path(__file__).resolve().parents[1]
    return token(
        {
            str(p.relative_to(root)): sha256_file(p)
            for d in ("openr2s", "toolbox", "recipes")
            for p in sorted((root / d).rglob("*"))
            if p.is_file() and p.suffix in (".py", ".json", ".c")
        }
    )


def asset_hash(path):
    if path.is_file():
        return sha256_file(path)
    if not path.is_dir():
        raise ValueError("Missing artifact " + str(path))
    if (path / "manifest.json").is_file():
        verify(path)
        return sha256_file(path / "manifest.json")
    files = sorted(path.rglob("*"))
    if any(p.is_symlink() for p in files):
        raise ValueError("Asset tree contains a symlink")
    return token({str(p.relative_to(path)): sha256_file(p) for p in files if p.is_file()})


def snapshot(out, plan, plugins):
    tools = build(plugins)
    out.mkdir()
    rows = []
    if plugins:
        for entry in read(plugins):
            tool = tools[entry["op"]]
            target = out / (tool.name + ".py")
            target.write_bytes(tool.source.read_bytes())
            rows.append(dict(entry, source=target.name, sha256=tool.digest))
    save(out / "plugins.json", rows)
    save(out / "plan.json", plan)
    save(out / "implementation.json", implementation())
    seal(out)
    return build(out / "plugins.json")


def validate(plan):
    if not isinstance(plan.get("hypothesis"), str) or not plan["hypothesis"].strip():
        raise ValueError("State the hypothesis")
    if not isinstance(plan.get("metrics"), dict) or not plan["metrics"]:
        raise ValueError("Specify metrics")
    score = {n["id"] for n in plan["steps"] if n.get("stage") == "score"}
    if len(score) == len(plan["steps"]):
        raise ValueError("Require a model stage")
    for name, m in plan["metrics"].items():
        if (
            not NAME.fullmatch(name)
            or m.get("direction") not in ("min", "max")
            or not m.get("unit")
            or m["ref"].split("/")[0] not in score
        ):
            raise ValueError(
                "Metrics must reference named scoring nodes and provide direction and unit"
            )
    if any(n["op"] == "sim_score" and n.get("stage") != "score" for n in plan["steps"]):
        raise ValueError("Use sim_score only for evaluation")


def inputs(path, cases, test):
    if not isinstance(cases, list) or not cases:
        raise ValueError("Empty case set")
    result = {}
    for item in cases:
        name = item["id"]
        if not NAME.fullmatch(name) or name in result:
            raise ValueError("Invalid or duplicate case")
        if item["split"] not in (("test",) if test else ("fit", "validation")):
            raise ValueError("Wrong split for phase")
        parse = lambda k: {n: (path.parent / f).resolve() for n, f in item.get(k, {}).items()}
        model, target = parse("assets"), parse("targets")
        if set(model) & set(target):
            raise ValueError("Target name also used for modeling")
        for a in model.values():
            for b in target.values():
                if a.is_relative_to(b) or b.is_relative_to(a):
                    raise ValueError("Overlapping model and target assets")
        result[name] = (item["split"], model, target)
    for _, a, _ in result.values():
        for _, _, b in result.values():
            if any(
                x.is_relative_to(y) or y.is_relative_to(x) for x in a.values() for y in b.values()
            ):
                raise ValueError("Model path overlaps scoring data")
    return result


def fingerprints(cases):
    data = {}
    for name, (split, model, target) in cases.items():
        for a in model.values():
            if a.is_dir() and (a / "scene.json").is_file():
                meta = read(a / "scene.json")
                if (
                    meta.get("schema") == "openr2s.interaction/1"
                    and meta["split"] != {"fit": "A", "validation": "B1", "test": "B2"}[split]
                ):
                    raise ValueError("Scene split differs from case " + name)
        hashes = {k: asset_hash(p) for k, p in {**model, **target}.items()}
        data[name] = dict(
            split=split,
            assets={k: hashes[k] for k in model},
            targets={k: hashes[k] for k in target},
        )
    return data


def guard(data, old=None):
    seen = set()
    previous = old or {}
    for name, case in [*previous.items(), *data.items()]:
        if old and name in old and name in data:
            raise ValueError("Repeated development case in test")
        for h in set(case["targets"].values()):
            if h in seen:
                raise ValueError("Repeated target across cases")
            seen.add(h)
    for c in [*previous.values(), *data.values()]:
        if set(c["assets"].values()) & seen:
            raise ValueError("Scoring data cannot be a model input")


def evaluation_key(plan, tools):
    nodes = [n for n in plan["steps"] if n.get("stage") == "score"]
    return token([nodes, plan["metrics"], {n["op"]: tools[n["op"]].digest for n in nodes}])


def execute(plan, cases_path, out, plugins=None, frozen=None):
    validate(plan)
    cases = inputs(cases_path, read(cases_path), bool(frozen))
    if any(out.is_relative_to(p) for _, a, b in cases.values() for p in [*a.values(), *b.values()]):
        raise ValueError("Write outside input assets")
    out.mkdir(parents=True, exist_ok=False)
    tools = snapshot(out / "spec", plan, plugins)
    runtime_cache = {}
    checks = {
        k: check(plan["steps"], tools, {**a, **b}, b, probe=True, cache=runtime_cache)
        for k, (_, a, b) in cases.items()
    }
    save(out / "preflight.json", checks)
    if not all(row["ok"] for row in checks.values()):
        raise ValueError("Preflight failed. Inspect preflight.json")
    data = fingerprints(cases)
    guard(data, read(frozen / "cases.json") if frozen else None)
    save(out / "cases.json", data)
    rows = {}
    for name, (split, model, targets) in cases.items():
        print("CASE", name, split, flush=True)
        handles = lambda table: {k: Artifact(str(v)) for k, v in table.items()}
        root = out / "cases" / name
        r = run(plan["steps"], root, handles(model), registry=tools, score_assets=handles(targets))
        seal(root)
        if any(s["state"] != "executed" for s in r.values()):
            raise ValueError("Incomplete case " + name + ". See results.json")
        values = {k: s["value"] for k, s in r.items()}
        row = {}
        for k, m in plan["metrics"].items():
            x = resolve({"$ref": m["ref"]}, values, {})
            if type(x) not in (int, float) or not math.isfinite(x):
                raise ValueError("Expected finite scalar " + k)
            row[k] = x
        rows[name] = row
    if fingerprints(cases) != data or implementation() != read(out / "spec/implementation.json"):
        raise ValueError("Implementation or assets changed during execution")
    verify(out / "spec")
    if frozen:
        verify(frozen)
        if sha256_file(frozen / "spec/manifest.json") != sha256_file(out / "spec/manifest.json"):
            raise ValueError("Frozen configuration changed")
    means = {
        s: {
            m: statistics.mean(rows[k][m] for k, c in data.items() if c["split"] == s)
            for m in plan["metrics"]
        }
        for s in sorted({c["split"] for c in data.values()})
    }
    report = dict(
        phase="test" if frozen else "development",
        hypothesis=plan["hypothesis"],
        evaluation=evaluation_key(plan, tools),
        spec=sha256_file(out / "spec/manifest.json"),
        frozen=sha256_file(frozen / "manifest.json") if frozen else None,
        metrics=plan["metrics"],
        scores=rows,
        means=means,
    )
    save(out / "report.json", report)
    seal(out)
    return report


def trial(plan_path, cases, out, plugins=None):
    return execute(read(plan_path), cases, out, plugins)


def verify_round(folder):
    verify(folder)
    verify(folder / "spec")
    r = read(folder / "report.json")
    if r["spec"] != sha256_file(folder / "spec/manifest.json"):
        raise ValueError("Wrong experiment specification")
    return r


def compare(a, b):
    x, y = verify_round(a), verify_round(b)
    if x["phase"] != "development" or y["phase"] != "development":
        raise ValueError("No test ranking")
    if (
        read(a / "cases.json") != read(b / "cases.json")
        or x["evaluation"] != y["evaluation"]
        or read(a / "spec/implementation.json") != read(b / "spec/implementation.json")
    ):
        raise ValueError("Unmatched cases, metrics or scoring procedure")
    delta = {}
    for s, values in x["means"].items():
        delta[s] = {}
        for m, v in values.items():
            w = y["means"][s][m]
            spec = x["metrics"][m]
            delta[s][m] = dict(
                before=v,
                after=w,
                unit=spec["unit"],
                improvement=(v - w) * (1 if spec["direction"] == "min" else -1),
            )
    return delta


def freeze(source, out):
    from shutil import copytree

    report = verify_round(source)
    if report["phase"] != "development" or "validation" not in report["means"]:
        raise ValueError("Freeze a validation run")
    out.mkdir(parents=True, exist_ok=False)
    copytree(source / "spec", out / "spec")
    save(out / "cases.json", read(source / "cases.json"))
    save(
        out / "lock.json",
        dict(
            source=sha256_file(source / "manifest.json"),
            spec=report["spec"],
            metrics=report["means"],
        ),
    )
    seal(out)


def locked(folder):
    verify(folder)
    verify(folder / "spec")
    lock = read(folder / "lock.json")
    if (
        sha256_file(folder / "spec/manifest.json") != lock["spec"]
        or read(folder / "spec/implementation.json") != implementation()
    ):
        raise ValueError("Different implementation or proposal")
    return sha256_file(folder / "manifest.json")


def test(frozen, cases, out):
    digest = locked(frozen)
    spec = frozen / "spec"
    report = execute(read(spec / "plan.json"), cases, out, spec / "plugins.json", frozen)
    if report["frozen"] != digest:
        raise ValueError("Version changed during test")
    return report


def select(store, version=None, rollback=False):
    """Append an explicit choice. Never mutate a run or a frozen version."""
    import fcntl

    store = store.resolve()
    if version is not None and store.is_relative_to(version.resolve()):
        raise ValueError("Keep history outside frozen directories")
    if version is None and not store.is_dir():
        raise ValueError("No selection history")
    store.mkdir(exist_ok=True, parents=True)
    with (store / ".lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        history = sorted(store.glob("[0-9]*.json"))
        if version is None:
            if len(history) < (2 if rollback else 1):
                raise ValueError("No such selection")
            event = read(history[-2 if rollback else -1])
            version = Path(event["path"])
            if locked(version) != event["sha256"]:
                raise ValueError("Version changed")
            if not rollback:
                return event
        event = dict(
            path=str(version.resolve()),
            sha256=locked(version),
            action="rollback" if rollback else "select",
        )
        if store.is_relative_to(version):
            raise ValueError("Keep history outside frozen directories")
        save(store / f"{len(history)+1:08d}.json", event)
        return event


def commands(parser):
    sub = parser.add_subparsers(dest="action", required=True)
    for action, keys in {
        "trial": ["plan", "cases", "out"],
        "compare": ["baseline", "candidate"],
        "judge": ["baseline", "candidate", "cases"],
        "freeze": ["source", "out"],
        "test": ["frozen", "cases", "out"],
        "replay": ["store", "cases", "out"],
        "select": ["store", "version"],
        "rollback": ["store"],
        "current": ["store"],
    }.items():
        p = sub.add_parser(action)
        for k in keys:
            p.add_argument(k, type=Path)
        if action == "judge":
            p.add_argument("--node", default="predict")
        if action == "trial":
            p.add_argument("--plugins", type=Path)


def dispatch(a):
    import os

    action = a.action
    for k, v in vars(a).items():
        if isinstance(v, Path):
            setattr(a, k, v.resolve())
    for k in ("out", "store"):
        path = getattr(a, k, None)
        if (
            path
            and os.getenv("OPENR2S_V2")
            and path.is_relative_to(Path(os.environ["OPENR2S_V2"]).resolve())
        ):
            raise ValueError("Keep experiment files outside V2")
    if action == "trial":
        return trial(a.plan, a.cases, a.out, a.plugins)
    if action == "judge":
        from .judgement import judge
        return judge(a.baseline, a.candidate, a.cases, a.node)
    if action == "compare":
        return compare(a.baseline, a.candidate)
    if action == "freeze":
        freeze(a.source, a.out)
        return read(a.out / "lock.json")
    if action == "test":
        return test(a.frozen, a.cases, a.out)
    if action == "replay":
        event = select(a.store)
        return test(Path(event["path"]), a.cases, a.out)
    return select(a.store, getattr(a, "version", None), action == "rollback")
