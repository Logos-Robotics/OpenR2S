"""Optional heavy examples run in separate interpreters to isolate their imports."""
import subprocess
import sys
from pathlib import Path

from .io import read, save, sha256_file


def _run(name, folder):
    script = Path(__file__).resolve().parents[1]/"recipes"/"objects"/name/"experiment.py"
    subprocess.run([sys.executable, "-B", str(script), str(folder)], check=True)
    return read(folder/"result.json")


def tissue(folder):
    return _run("tissue", folder)


def car(folder):
    from .recipes import fit_car
    result = _run("car", folder)
    fit_car(folder, simulate=True)
    result["pullback"] = read(folder / "evaluation/mj_checks.json")
    save(folder / "result.json", result)
    return result


def assemble(chapters, folder):
    """Re-encode to a common frame size and timebase without changing the order."""
    import cv2
    import imageio_ffmpeg
    import tempfile
    labels = ["Real interaction","Simulation","Robot replay","Novel task"]
    marks = [";FFMETADATA1"]
    report = []
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        paths = []
        total = 0
        ff = imageio_ffmpeg.get_ffmpeg_exe()
        for index, (clip, title) in enumerate(zip(chapters, labels)):
            path = Path(tmp)/f"{index}.mp4"
            subprocess.run([ff, "-v","error", "-nostdin","-i",str(clip.resolve()),"-map","0:v:0","-an",
                "-map_metadata","-1","-map_chapters","-1","-vf",
                "fps=30,scale=1920:1080:force_original_aspect_ratio=decrease:force_divisible_by=2,pad=1920:1080:(ow-iw)/2:(oh-ih)/2,setsar=1",
                "-pix_fmt","yuv420p","-c:v","libx264","-threads","3","-bf","0","-crf","17",str(path)], check=True)
            cap = cv2.VideoCapture(str(path))
            count = round(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            if count < 1:
                raise ValueError("Empty chapter")
            marks.extend(["[CHAPTER]","TIMEBASE=1/30",f"START={total}",f"END={total+count}",f"title={title}"])
            report.append(dict(title=title, first_frame=total, frames=count, input_sha256=sha256_file(clip)))
            total += count
            paths.append(f"file '{path.name}'")
        (Path(tmp)/"list.txt").write_text("\n".join(paths)+"\n")
        (Path(tmp)/"metadata").write_text("\n".join(marks)+"\n")
        result = folder/"four_stages.mp4"
        subprocess.run([ff,"-v","error","-f","concat","-i","list.txt","-i","metadata","-map","0:v",
                        "-map_chapters","1","-c:v","copy","-movflags","+faststart",str(result)], cwd=tmp, check=True)
    video = cv2.VideoCapture(str(result))
    n = 0
    while video.grab():
        n += 1
    video.release()
    if total != n:
        raise RuntimeError("Video length changed")
    save(folder/"chapters.json", report)
    return {"frames":total,"fps":30,"chapters":len(report)}
