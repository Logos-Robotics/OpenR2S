"""Read-only comparison with an explicitly supplied Deform360 RSI 01 run."""

from pathlib import Path
import argparse
from collections import Counter
import numpy as np
from .deform360 import ROT
from .io import read, save, seal, verify, sha256_file


def audit(root, prior, out):
    verify(root)
    study = root / "study"
    frozen = read(study / "frozen.json")
    report = read(study / "report.json")
    if report["frozen"] != sha256_file(study / "frozen.json"):
        raise ValueError("Frozen model hash changed")
    previous = read(prior / "candidate.json")
    prior_lock = read(prior / "frozen.json")
    rows = {}
    for obj, choice in frozen["objects"].items():
        tag = choice["champion"]
        validation = read(prior / (obj + "-residual.json"))
        if validation != prior_lock["params"][obj]:
            raise ValueError("Baseline differs from its validation lock")
        # Decide from the two B1 scores, before inspecting either B2 score.
        promote = choice["validation"][tag] < validation["new_B1"]
        data = dict(
            op=choice["candidates"][tag]["op"],
            tag=tag,
            engine_b1_mm=choice["validation"][tag],
            baseline_b1_mm=validation["new_B1"],
            preferred_by_validation="professional" if promote else "incumbent",
            episodes=[],
        )
        for e in range(7, 10):
            entry = next(
                item
                for item in previous["episodes"]
                if item["episode"] == e and item["object"] == obj
            )
            source = (prior / entry["source"]).resolve()
            if not source.is_relative_to(prior.resolve()):
                raise ValueError("Invalid prior path")
            verify(source)
            if sha256_file(source / "prediction.npz") != entry["sha"]:
                raise ValueError("Unexpected baseline")
            case = study / "B2" / obj / str(e)
            result = case / tag / "simulation/solve/output"
            verify(result)
            with np.load(case / "observations.npz") as truth, np.load(
                source / "prediction.npz"
            ) as old, np.load(result / "prediction.npz") as new:
                if not (
                    np.array_equal(old["frames"], truth["frames"])
                    and np.array_equal(old["indices"], truth["ids"])
                    and np.array_equal(new["frames"], truth["frames"])
                    and np.array_equal(new["ids"], truth["ids"])
                ):
                    raise ValueError("Frames or material indices differ")
                a = old["xyz"] @ ROT.T
                b = new["xyz"]
                if not np.allclose(a[0], b[0], atol=1.0e-6):
                    raise ValueError("Baseline geometry differs")

                def epe(x):
                    return float(1000 * np.linalg.norm((x - truth["xyz"])[1:], axis=-1).mean())

                scores = [epe(a), epe(b)]
                if not np.allclose(
                    scores,
                    [
                        entry["candidate_epe_mm"],
                        report["objects"][obj]["controls"][tag]["mm"][e - 7],
                    ],
                    atol=1.0e-4,
                ):
                    raise ValueError("Reported score differs from saved states")
                data["episodes"].append(
                    dict(
                        episode=e,
                        baseline_mm=scores[0],
                        engine_mm=scores[1],
                        profile=read(result / "request.json")["profile"],
                        prediction_sha256=sha256_file(result / "prediction.npz"),
                    )
                )
        for k in ("engine_mm", "baseline_mm"):
            data[k] = float(np.mean([s[k] for s in data["episodes"]]))
        data["selected_mm"] = data["engine_mm" if promote else "baseline_mm"]
        rows[obj] = data
    counts = Counter((read(p)["op"], read(p)["state"]) for p in study.rglob("status.json"))
    summary = dict(
        frozen=report["frozen"],
        baseline=sha256_file(prior / "candidate.json"),
        counts={f"{k}/{s}": n for (k, s), n in counts.items()},
        objects=rows,
        macro_mm={
            k: float(np.mean([r[k] for r in rows.values()]))
            for k in ("baseline_mm", "engine_mm", "selected_mm")
        },
    )
    out.mkdir(parents=True, exist_ok=False)
    save(out / "comparison.json", summary)
    seal(out)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "prior", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    print(audit(a.root, a.prior, a.out)["macro_mm"])
