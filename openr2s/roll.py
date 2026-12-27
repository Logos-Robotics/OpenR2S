"""Fixed side-view rolling experiment. Observation, drive, fit and score have separate interfaces."""
import csv
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

from recipes.objects.car.dynamics import rollout
from .io import read, save, sha256_file, seal


def prediction(v0, times, acceleration, decay):
    # Integrate in SI, sample on the measured image clock.
    rows = np.asarray(rollout(v0, acceleration, decay, float(times[-1]) + .002))
    return np.interp(times, rows[:, 0], rows[:, 1])


def synthetic(folder):
    """Two independent generated clips. The camera sees only rendered pixels."""
    cfg = {"object": "marked rolling toy", "source": "synthetic",
           "pixels_per_metre": 1200, "marker": "green", "trials": []}
    fps = 30
    for role, v0 in [("fit", .11), ("holdout", .20)]:
        path = folder / (role + ".avi")
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (720, 200))
        if not writer.isOpened():
            raise RuntimeError("OpenCV needs Motion JPEG support")
        try:
            for x in prediction(v0, np.arange(46) / fps, .22, .78):
                frame = np.full((200, 720, 3), (46, 34, 22), np.uint8)
                u = round(85 + x * cfg["pixels_per_metre"])
                cv2.line(frame, (0, 145), (719, 145), (116, 108, 92), 2)
                cv2.rectangle(frame, (u-63, 97), (u+63, 129), (39, 173, 235), -1)
                cv2.fillConvexPoly(frame, np.int32([[u-50,98],[u-27,76],[u+17,76],[u+49,98]]),
                                   (65, 131, 194))
                for du in [-41, 41]:
                    cv2.circle(frame, (u+du, 129), 16, (10, 10, 10), -1)
                    cv2.circle(frame, (u+du, 129), 8, (166, 169, 177), -1)
                cv2.circle(frame, (u, 113), 8, (0, 255, 0), -1)
                writer.write(frame)
        finally:
            writer.release()
        cfg["trials"].append({"role":role, "video":path.name, "v0_m_s":v0})
    save(folder / "case.json", cfg)
    return folder / "case.json"


def observe(path, px_m):
    video = cv2.VideoCapture(str(path))
    points = []
    try:
        while True:
            ok, im = video.read()
            if not ok:
                break
            mask = cv2.inRange(cv2.cvtColor(im, cv2.COLOR_BGR2HSV), (43, 115, 90), (81, 255, 255))
            count, _, stats, centres = cv2.connectedComponentsWithStats(mask)
            ids = [k for k in range(1, count) if stats[k, cv2.CC_STAT_AREA] >= 25]
            if len(ids) != 1:
                raise ValueError(f"Expected one green marker at frame {len(points)} in {path.name}")
            points.append((video.get(cv2.CAP_PROP_POS_MSEC) / 1000, centres[ids[0], 0]))
        frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        video.release()
    if len(points) < 10 or (frames > 0 and frames != len(points)):
        raise ValueError("Need a readable, trimmed release clip with at least ten frames")
    t, x = np.array(points).T
    if not np.isfinite(points).all() or np.any(np.diff(t) <= 0) or t[-1] - t[0] > 15:
        raise ValueError("Expected increasing video timestamps over at most 15 seconds")
    return t - t[0], (x - x[0]) / px_m


def fit_case(case, folder):
    cfg = read(case)
    if cfg.get("marker") != "green" or not cfg.get("object"):
        raise ValueError("Specify object and marker=green")
    px = float(cfg["pixels_per_metre"])
    if not np.isfinite(px) or px <= 0:
        raise ValueError("Invalid image scale")
    trials = []
    seen = set()
    for row in cfg["trials"]:
        video = (case.parent / row["video"]).resolve(strict=True)
        v0 = float(row["v0_m_s"])
        if row["role"] not in ("fit", "holdout") or not (0 <= v0 <= 10):
            raise ValueError("Invalid split or initial speed")
        key = sha256_file(video)
        if key in seen:
            raise ValueError("Duplicate recording in experiment")
        seen.add(key)
        trials.append((row["role"], video, v0, key))
    if {s for s, *_ in trials} != {"fit", "holdout"}:
        raise ValueError("Both fit and holdout clips are required")
    save(folder/"inputs.json", {"config_sha256": sha256_file(case), "trials":[
        {"role":s, "v0_m_s":v, "sha256":h} for s, _, v, h in trials]})
    training = [(v, *observe(p, px)) for s, p, v, h in trials if s == "fit"]

    def residual(z):
        return np.concatenate([(prediction(v, t, *z) - x)[1:] * px / np.sqrt(len(x)-1)
                               for v, t, x in training])

    ans = least_squares(residual, [.10, .25], bounds=([0,0],[.4,1.2]), max_nfev=80)
    if not ans.success:
        raise RuntimeError(ans.message)
    params = {"a0_m_s2":float(ans.x[0]), "k_s2":float(ans.x[1])}
    frozen = folder/"parameters.json"
    save(frozen, params)
    lock = sha256_file(frozen)
    scores = []
    for i, (role, path, v, h) in enumerate(trials):
        if sha256_file(frozen) != lock or sha256_file(path) != h:
            raise ValueError("Inputs changed after fitting")
        t, x = observe(path, px)
        y = prediction(v, t, params["a0_m_s2"], params["k_s2"])
        rmse = lambda e: float(1000 * np.sqrt(np.mean(e[1:]**2)))
        scores.append({"role":role, "frames":len(t), "rmse_mm":rmse(y-x),
                       "constant_speed_rmse_mm":rmse(t*v-x)})
        with (folder/f"track-{i+1}.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["time_s","observed_m","predicted_m","constant_speed_m"])
            w.writerows(zip(t, x, y, t*v))
    report = {"object":cfg["object"],"source":cfg.get("source","user"),
              "parameters_sha256":lock, "scores":scores}
    save(folder/"metrics.json", report)
    seal(folder)
    return report
