"""Measure response of both domains to the reaction force on matched development scenes."""

from pathlib import Path
import argparse, json
import numpy as np
from openr2s.lab import compare
from openr2s.io import read, verify


def evaluate(control, coupled):
    delta = compare(control, coupled)
    rows = {}
    for k, item in read(control / "cases.json").items():
        if item["split"] != "validation":
            continue
        a, b = [root / "cases" / k / "predict/output" for root in (control, coupled)]
        profiles = []
        for path, mode in [(a, "one_way"), (b, "two_way")]:
            verify(path)
            req = read(path / "request.json")
            if (
                req["engine"] != "cosim"
                or req["scene_sha256"] != item["assets"]["scene"]
                or req["mode"] != mode
            ):
                raise ValueError("Expected matched one-way and two-way cases")
            profiles.append(
                {n: v for n, v in req["profile"].items() if n not in ("mode", "device")}
            )
        if profiles[0] != profiles[1]:
            raise ValueError("Different model parameters")

        def distance(name, key):
            with np.load(a / name) as x, np.load(b / name) as y:
                return 1000 * float(np.linalg.norm(x[key][1:] - y[key][1:], axis=-1).mean())

        with np.load(a / "interface.npz") as x, np.load(b / "interface.npz") as y:
            if x["core_N"].any() or np.max(np.linalg.norm(y["core_N"], axis=1)) == 0:
                raise ValueError("Invalid reaction control")
            impulse = y["dt"] * np.stack([y["core_N"], y["skin_N"]], axis=1)
            measured = y["delta_p"] - y["dt"] * y["external_N"]
            residual = np.linalg.norm(measured - impulse, axis=2)
            rows[k] = dict(
                core_change_mm=distance("interface.npz", "core_xyz"),
                skin_change_mm=distance("prediction.npz", "xyz"),
                steps=len(impulse),
                min_J=float(y["min_J"].min()),
                peak_interface_imbalance_Ns=float(np.linalg.norm(impulse.sum(1), axis=1).max()),
                rms_measured_error_Ns=np.sqrt((residual**2).mean(0)).tolist(),
            )
    if not rows:
        raise ValueError("No validation cases")
    means = {
        k: float(np.mean([v[k] for v in rows.values()]))
        for k in ["core_change_mm", "skin_change_mm"]
    }
    return dict(validation=delta["validation"], mean_response=means, cases=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("control", type=Path)
    p.add_argument("coupled", type=Path)
    args = p.parse_args()
    print(json.dumps(evaluate(args.control, args.coupled), indent=2, allow_nan=False))
