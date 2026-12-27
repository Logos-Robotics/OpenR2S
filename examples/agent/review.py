"""Write a material-point proposal for a reviewed lab trial. Does not select or deploy it."""

import argparse, json
from pathlib import Path


def proposal(body, device, variant):
    p = json.loads(Path(__file__).with_name("adaptive.json").read_text())
    p["steps"] = [n for n in p["steps"] if n["id"] in ("route", "spacing", "predict", "tracks")]
    route, scale, sim, score = p["steps"]
    task = "driven_" + body
    route["inputs"]["needs"] = [task]
    a = sim["inputs"]
    a.update(task=task, device=device)
    if variant == "fixed":
        p["hypothesis"] = "Warp with a fixed 18 mm contact footprint"
        p["steps"].remove(scale)
        a["radius"] = 0.018
    elif variant == "compact":
        p["hypothesis"] = (
            "Localize the pad response with a compact kernel and a smaller neighborhood"
        )
        a.update(k=10, contact="compact", retention=0.76)
        scale["inputs"]["factor"] = 1.8
    elif variant == "compliant":
        p["hypothesis"] = "Reduce grip and retain less velocity to limit overshoot"
        a.update(grip=0.38, retention=0.70, k=12)
        scale["inputs"]["factor"] = 1.6
    elif variant == "wide":
        p["hypothesis"] = (
            "Spread pad motion through a wider support with firmer distance constraints"
        )
        a.update(k=24, stiffness=0.72)
        scale["inputs"]["factor"] = 3.5
    elif variant != "adaptive":
        raise ValueError("Unknown variant")
    p["metrics"] = {
        k: dict(ref="tracks/metrics/scores/0/" + k, unit="mm", direction="min")
        for k in (
            "epe_mm",
            "center_mm",
            "centered_mm",
            "p95_mm",
            "final_mm",
            "step_mm",
            "excess_floor_mm",
        )
    }
    return p


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("body", choices=("solid", "strand"))
    ap.add_argument("device", choices=("2", "3"))
    ap.add_argument("variant", choices=("fixed", "adaptive", "compact", "wide", "compliant"))
    args = ap.parse_args()
    print(json.dumps(proposal(args.body, args.device, args.variant), indent=2))
