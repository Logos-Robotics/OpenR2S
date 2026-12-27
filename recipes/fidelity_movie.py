"""Join adjacent, sealed production chunks without re-timing their states."""
import argparse
from pathlib import Path
import subprocess

import cv2 as cv

from openr2s.io import read, save, seal, verify, sha256_file


def assemble(parts, out):
    jobs = []
    paths = []
    for folder in parts:
        verify(folder)
        job = read(folder / "job.json")
        if (job["purpose"] != "final" or job["renderer"] != "cycles" or not job.get("fps")
                or read(folder / "result.json")["engine"]["engine"] != "CYCLES"):
            raise ValueError("Expected a production render with known fps")
        for key in ("object", "physics", "source", "fps", "size", "samples", "cache", "animated"):
            if jobs and job.get(key) != jobs[0].get(key):
                raise ValueError("Unmatched " + key)
        paths.extend((n, folder / f"{n:04d}.png") for n in job["frames"])
        jobs.append(job)
    if not paths or any(b[0] != a[0]+1 for a, b in zip(paths, paths[1:])):
        raise ValueError("Expected adjacent frames in ascending order")
    fps = jobs[0]["fps"]
    out.mkdir(parents=True, exist_ok=False)
    dest = out / "render.mp4"
    cmd = ["ffmpeg", "-v", "error", "-n", "-f", "image2pipe", "-framerate", str(fps),
           "-i", "pipe:0", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "15",
           "-threads", "4", "-movflags", "+faststart", str(dest)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for _, path in paths:
            proc.stdin.write(path.read_bytes())
    if proc.returncode:
        raise RuntimeError("Video encoding failed")
    cap = cv.VideoCapture(str(dest))
    count = 0
    try:
        if abs(cap.get(cv.CAP_PROP_FPS)-fps) > .01:
            raise ValueError("Unexpected output clock")
        while True:
            ok, img = cap.read()
            if not ok:
                break
            if list(img.shape[1::-1]) != jobs[0]["size"]:
                raise ValueError("Video size changed")
            count += 1
    finally:
        cap.release()
    if count != len(paths):
        raise ValueError("Incomplete movie")
    save(out / "movie.json", dict(frames=count, first=paths[0][0], last=paths[-1][0],
                                  fps=fps, parts=[sha256_file(p / "manifest.json") for p in parts]))
    seal(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parts", nargs="+", type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    assemble(args.parts, args.out)
