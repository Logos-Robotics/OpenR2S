"""Validate graph structure, external inputs, dependencies and optional runtime availability."""

from pathlib import Path
from .executor import ID, refs, LINKS
from .registry import required_task, match
from . import engines


def handles(x):
    if isinstance(x, list):
        for v in x:
            yield from handles(v)
    if isinstance(x, dict):
        if any(k.startswith("$") for k in x):
            if len(x) != 1 or not set(x) & {"$data", "$ref"}:
                raise ValueError("Malformed reference")
            k, v = next(iter(x.items()))
            if not isinstance(v, str) or not v:
                raise ValueError("Invalid reference")
            yield k, v
        else:
            for v in x.values():
                yield from handles(v)


def check(plan, registry, assets, targets=(), probe=False, cache=None):
    if not isinstance(plan, list) or not 1 <= len(plan) <= 100:
        raise ValueError("Expected 1..100 nodes")
    nodes = {}
    for n in plan:
        if (
            not isinstance(n, dict)
            or not isinstance(n.get("id"), str)
            or not ID.fullmatch(n["id"])
            or n["id"] in nodes
        ):
            raise ValueError("Invalid or duplicate node id")
        if (
            not isinstance(n.get("op"), str)
            or not isinstance(n.get("inputs", {}), dict)
            or n.get("stage", "model") not in ("model", "score")
        ):
            raise ValueError("Invalid node")
        nodes[n["id"]] = n
    status = {}
    if cache is None:
        cache = {}
    for key, n in nodes.items():
        op = n["op"]
        tool = registry.get(op)
        args = n.get("inputs", {})
        need = set(tool.required) if tool else set()
        errors = [] if tool else ["Unknown operation " + op]
        missing = []
        if "dest" in args:
            errors.append("Output is controller-assigned")
        if tool and tool.tasks:
            task = args.get("task", tool.tasks[0])
            if task not in tool.tasks:
                errors.append("Choose a task from " + str(tool.tasks))
            else:
                if "task" in args or "task" not in tool.required:
                    need.update(required_task(op[4:], task))
                device = str(args.get("device", "cpu"))
                if (
                    ("task" in args or "task" not in tool.required)
                    and ("device" not in need or "device" in args)
                    and device not in tool.task_devices(task)
                ):
                    errors.append("Choose device from " + str(tool.task_devices(task)))
                if probe:
                    if op not in cache:
                        cache[op] = engines.runtime(op[4:])[1]
                    missing.extend(cache[op]["missing"])
        if op == "sim_cosim":
            from .cosim import options

            try:
                params = options(
                    {k: v for k, v in args.items() if not list(handles(v)) and v is not None}
                )
            except ValueError as exc:
                errors.append(str(exc))
            else:
                for role in ("core", "skin"):
                    if probe and role in params:
                        name = params[role]
                        if "sim_" + name not in cache:
                            cache["sim_" + name] = engines.runtime(name)[1]
                        missing.extend(cache["sim_" + name]["missing"])
                route = args.get("route")
                if isinstance(route, dict) and isinstance(route.get("$ref"), str):
                    source = nodes.get(route["$ref"].split("/")[0], {})
                    config = source.get("inputs", {})
                    if source.get("op") == "sim_route" and config.get("device") is not None:
                        errors.append("Use an unfiltered route for mixed CPU/GPU coupling")
                    if (
                        isinstance(config.get("needs"), list)
                        and "driven_solid" not in config["needs"]
                    ):
                        errors.append("Route must include driven_solid")
        if tool and tool.source:
            for name, x in args.items():
                if name == "device":
                    continue
                t = {**tool.required, **tool.optional}.get(name)
                if not t or (not list(handles(x)) and not match(t, x)):
                    errors.append("Invalid extension input " + name)
            if str(args.get("device", "cpu")) not in tool.devices:
                errors.append("Incompatible extension device")
        for name, anchor in LINKS.items():
            x = args.get(name)
            if isinstance(x, dict) and str(x.get("$ref", "")).endswith("/dest"):
                need.discard(anchor)
        missing.extend(sorted(k for k in need if args.get(k) is None))
        for kind, ref in handles(args):
            if kind == "$data":
                if ref not in assets or not Path(assets[ref]).exists():
                    missing.append("asset " + ref)
                if ref in targets and n.get("stage") != "score":
                    errors.append("Target is score-only: " + ref)
            else:
                src = ref.split("/")[0]
                if src not in nodes:
                    missing.append("node " + src)
                elif n.get("stage") != "score" and nodes[src].get("stage") == "score":
                    errors.append("Score output cannot drive a model")
                elif "/" in ref:
                    source = registry.get(nodes[src]["op"])
                    if (
                        source
                        and source.source
                        and ref.split("/")[1] not in {*source.outputs, "anchor", "dest"}
                    ):
                        errors.append("Unknown external tool output " + ref)
        status[key] = dict(
            op=op, missing=missing, errors=errors, dependencies=sorted(set(refs(args)))
        )
    pending = set(nodes)
    while pending:
        ready = [k for k in pending if not pending.intersection(status[k]["dependencies"])]
        if not ready:
            for k in pending:
                status[k].update(
                    state="blocked", errors=["Cyclic dependency or dependent on cycle"]
                )
            break
        for k in ready:
            r = status[k]
            blocked = any(status[x]["state"] != "ready" for x in r["dependencies"] if x in nodes)
            r["state"] = (
                "invalid"
                if r["errors"]
                else "missing_inputs" if r["missing"] else "blocked" if blocked else "ready"
            )
            pending.remove(k)
    return dict(ok=all(s["state"] == "ready" for s in status.values()), nodes=status)
