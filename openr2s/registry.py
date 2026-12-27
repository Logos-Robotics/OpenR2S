"""Single registry for built-in adapters and explicitly trusted Python tools."""

from dataclasses import dataclass
from pathlib import Path
import re, sys, subprocess
from . import engines
from .native import OPS
from .fidelity_graph import REQUIRED
from .io import read, save, seal, sha256_file
from .fem import device_env

NAME = re.compile(r"[A-Za-z][A-Za-z_0-9]{0,63}")
EXTRA = {
    "sim_route": ["needs"],
    "sim_compare": ["runs"],
    "sim_blend": ["runs", "weights"],
    "sim_score": ["runs", "observations"],
}
TYPES = {"artifact", "number", "integer", "boolean", "string", "object", "array", "json"}


def required_task(engine, task):
    keys = []
    if task in ("push", "drawer", "hinge"):
        keys.append("drive")
    if task == "fit_gravity":
        keys.append("source")
    if task.startswith("driven_"):
        keys.extend(["scene", "route"])
        if engine in engines.GPU_DRIVES:
            keys.append("device")
    if engine == "isaac":
        keys.append("device")
    return keys


@dataclass(frozen=True)
class Tool:
    name: str
    kind: str
    required: dict
    outputs: object
    description: str
    optional: object = None
    units: str = "SI"
    constraints: object = ""
    source: object = None
    digest: str = ""
    devices: tuple = ("cpu",)
    tasks: tuple = ()
    timeout: int = 300

    def card(self, probe=False):
        c = dict(
            op=self.name,
            kind=self.kind,
            description=self.description,
            required=self.required,
            optional=self.optional or {},
            outputs=self.outputs,
            units=self.units,
            preconditions=self.constraints,
            devices=list(self.devices),
        )
        if probe and self.name == "sim_cosim":
            c["ports"] = {
                k: {v: engines.runtime(v)[1] for v in self.required[k]} for k in ("core", "skin")
            }
        if self.tasks:
            engine = self.name[4:]
            c["tasks"] = {
                k: dict(
                    required=required_task(engine, k),
                    devices=self.task_devices(k),
                    defaults=engines.SPECIAL.get(k, {}),
                )
                for k in self.tasks
            }
            if probe:
                c["runtime"] = engines.runtime(engine)[1]
        if self.source:
            c.update(source_sha256=self.digest, timeout_s=self.timeout)
        return c

    def task_devices(self, task):
        if task.startswith("driven_"):
            return ["2", "3"] if self.name[4:] in engines.GPU_DRIVES else ["cpu"]
        return list(self.devices)

    def invoke(self, node, folder, outputs, assets, defaults):
        from . import executor, fidelity_graph

        if self.kind == "algorithm":
            return executor.native_step(node, folder, outputs, assets, defaults)
        if self.kind == "recipe":
            return fidelity_graph.perform(
                self.name, folder, node.get("inputs", {}), outputs, assets
            )
        if self.source:
            return extension(self, node.get("inputs", {}), folder, outputs, assets)
        return engines.perform(self.name, folder, node.get("inputs", {}), outputs, assets)


def build(manifest=None):
    result = {}

    def add(tool):
        if tool.name in result or not NAME.fullmatch(tool.name):
            raise ValueError("Invalid or duplicate operation " + tool.name)
        result[tool.name] = tool

    for k, s in OPS.items():
        add(
            Tool(
                k,
                "algorithm",
                {n: t for n, t in s["input"]["required"].items() if n != "dest"},
                s["outputs"],
                s["description"],
                s["input"].get("optional"),
                s["units"],
                s["preconditions"],
            )
        )
    for k, req in REQUIRED.items():
        devices = (
            ("2", "3")
            if k in ("shark_support", "plush_fem")
            else ("cpu", "2", "3") if k in ("fidelity_render", "fidelity_trial") else ("cpu",)
        )
        add(
            Tool(
                k,
                "recipe",
                dict.fromkeys(req, "required"),
                ["dest", "result", "anchor", "selected_dir"],
                k.replace("_", " "),
                devices=devices,
                constraints="See docs/fidelity.md and the recipe input contracts",
            )
        )
    for k, tasks in engines.TASKS.items():
        devices = (
            ("2", "3")
            if k in ("isaac", "rsi")
            else ("cpu", "2", "3") if k in engines.GPU_DRIVES else ("cpu",)
        )
        required = {"task": "task name"} if k in ("sapien", "rsi") else {}
        add(
            Tool(
                "sim_" + k,
                "engine",
                required,
                ["dest", "metrics", "anchor", "task-specific artifacts"],
                k + " / " + ", ".join(tasks),
                optional={"device": "physical id or cpu", "task": "see task-specific requirements"},
                devices=devices,
                tasks=tasks,
                constraints="Requires "
                + engines.PACKAGES[k]
                + " and registered scene inputs where applicable",
            )
        )
    from .cosim import CHOICES, LIMITS, REQUIRED as COUPLING_INPUTS

    add(
        Tool(
            "sim_cosim",
            "operation",
            {k: CHOICES.get(k, "artifact") for k in COUPLING_INPUTS},
            ["dest", "metrics", "prediction", "interface", "anchor"],
            "Step a CPU volume and GPU particle skin with bidirectional force exchange",
            optional={
                "mode": CHOICES["mode"],
                **{k: dict(min=a, max=b, default=v) for k, (a, b, v) in LIMITS.items()},
            },
            devices=CHOICES["device"],
            constraints="QC-passed solid and unfiltered driven_solid route. Default two_way. one_way disables reaction.",
        )
    )
    for op, required in EXTRA.items():
        add(
            Tool(
                op,
                "operation",
                dict.fromkeys(required, "required"),
                ["dest", "metrics", "anchor"] + (["prediction"] if op == "sim_blend" else []),
                op.replace("_", " "),
            )
        )
    if manifest:
        path = Path(manifest).resolve(strict=True)
        for row in read(path):
            source = (path.parent / row["source"]).resolve(strict=True)
            if (
                not source.is_relative_to(path.parent)
                or source.suffix != ".py"
                or not source.is_file()
            ):
                raise ValueError("Use a local Python file under the extension manifest")
            digest = sha256_file(source)
            if row.get("sha256", digest) != digest:
                raise ValueError("Tool source changed")
            required, optional, outputs = row["required"], row.get("optional", {}), row["outputs"]
            if (
                "device" in {*required, *optional}
                or not outputs
                or set(required) & set(optional)
                or set(outputs) & {"dest", "anchor", "files"}
            ):
                raise ValueError("Invalid tool interface")
            for spec in [required, optional, outputs]:
                if not isinstance(spec, dict) or any(
                    not NAME.fullmatch(k) or v not in TYPES for k, v in spec.items()
                ):
                    raise ValueError("Unknown interface type")
            timeout = row.get("timeout_s", 300)
            devices = tuple(row.get("devices", ["cpu"]))
            if (
                type(timeout) != int
                or not 1 <= timeout <= 86400
                or not devices
                or set(devices) - {"cpu", "2", "3"}
            ):
                raise ValueError("Invalid resource specification")
            add(
                Tool(
                    row["op"],
                    "extension",
                    required,
                    outputs,
                    row["description"],
                    optional,
                    row["units"],
                    row.get("preconditions", ""),
                    source,
                    digest,
                    devices,
                    timeout=timeout,
                )
            )
    return result


def match(t, x):
    from .executor import Artifact

    return {
        "artifact": isinstance(x, Artifact),
        "number": type(x) in (int, float),
        "integer": type(x) == int,
        "boolean": type(x) == bool,
        "string": type(x) == str,
        "object": type(x) == dict,
        "array": type(x) == list,
        "json": True,
    }[t]


def extension(tool, inputs, folder, outputs, assets):
    from .executor import Artifact, resolve, check_paths

    try:
        data = resolve(inputs, outputs, assets)
    except ValueError as e:
        if str(e).startswith("missing registered data"):
            return dict(state="missing_inputs", missing=[str(e)])
        raise
    device = str(data.pop("device", "cpu"))
    if device not in tool.devices:
        raise ValueError("Incompatible device")
    missing = [n for n in tool.required if data.get(n) is None]
    if missing:
        return dict(state="missing_inputs", missing=missing)
    fields = {**tool.required, **tool.optional}
    for key, value in data.items():
        if fields.get(key) == "artifact" and isinstance(value, dict) and set(value) == {"npy"}:
            data[key] = value["npy"]
        if key not in fields or not match(fields[key], data[key]):
            raise ValueError("Invalid extension input " + key)
    check_paths(data)
    script = folder / "tool.py"
    script.write_bytes(tool.source.read_bytes())
    if sha256_file(script) != tool.digest:
        raise ValueError("Tool changed before launch")
    dest = folder / "output"
    dest.mkdir()
    save(folder / "input.json", data)
    with engines.reserve(device), (folder / "worker.log").open("xb") as log:
        job = subprocess.run(
            [sys.executable, "-I", "-B", "tool.py"],
            cwd=folder,
            env=device_env(device),
            timeout=tool.timeout,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    if job.returncode:
        raise RuntimeError(
            "Tool failed, see worker.log: "
            + (folder / "worker.log").read_text(errors="replace")[-250:]
        )
    if (folder / "result.json").is_symlink():
        raise ValueError("Invalid result path")
    value = read(folder / "result.json")
    if not isinstance(value, dict) or set(value) != set(tool.outputs):
        raise ValueError("Extension output signature mismatch")
    if dest.is_symlink() or any(p.is_symlink() for p in dest.rglob("*")):
        raise ValueError("Symlinks are not outputs")
    for k, t in tool.outputs.items():
        if t == "artifact":
            f = (dest / value[k]).resolve(strict=True)
            if not f.is_relative_to(dest.resolve()):
                raise ValueError("Artifact outside output")
            value[k] = Artifact(str(f))
        elif not match(t, value[k]):
            raise ValueError("Invalid extension output " + k)
    seal(dest)
    token = sha256_file(dest / "manifest.json")
    save(
        folder / "receipt.json",
        dict(
            op=tool.name,
            source=tool.digest,
            input=sha256_file(folder / "input.json"),
            manifest=token,
            result=sha256_file(folder / "result.json"),
            device=device,
        ),
    )
    return dict(
        state="executed",
        value=dict(value, dest=Artifact(str(dest.resolve())), anchor=token),
        receipt=sha256_file(folder / "receipt.json"),
    )
