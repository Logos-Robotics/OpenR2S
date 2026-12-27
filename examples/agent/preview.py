"""Display the frozen Warp/SOFA blend or step coupling on two pre-existing Deform360 camera assets."""
from pathlib import Path
import argparse
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from openr2s.io import read,save,seal,verify,sha256_file
from openr2s.lab import verify_round
from openr2s.deform360 import ROT
from openr2s.gpu_film import rebind,render

def prepare(prior,trial,assets,out):
    report=verify_round(trial)
    if report["phase"]!="test":raise ValueError("Expected a frozen test")
    records={}
    out.mkdir(parents=True,exist_ok=False)
    for obj in ("102-stress-ball","096-octopus"):
        name="case_"+obj.replace("-","_")+"_7"
        stem=obj+"-7-001_cam0"
        result=trial/"cases"/name/"predict/output"
        scene=prior/"inputs"/obj/"7"
        verify(scene)
        verify(result)
        req=read(result/"request.json")
        coupled = req["engine"]=="cosim" and req["mode"]=="two_way" and (req["core"], req["skin"])==("sofa","warp")
        blended = req["engine"]=="blend" and [r['engine'] for r in req["profile"]["parts"]]==["warp","sofa"]
        if req["scene_sha256"]!=sha256_file(scene/"manifest.json") or not (coupled or blended):
            raise ValueError("Wrong scene or control")
        with np.load(result/"prediction.npz") as pred,np.load(scene/"initial.npz") as init,np.load(assets/(stem+".npz")) as f:
            if not (np.array_equal(f["frames"],pred["frames"]) and np.allclose(ROT@f["poses"][...,:3,:],init["poses"][...,:3,:]) and np.allclose(f["gap"],init["openings"])):
                raise ValueError("Frame or drive mismatch")
            data={k:f[k] for k in ("frames","gap","poses","box","K","cam","hz","colors","mat","faces","floor")}
            data["vertices"]=rebind(f["vertices"][0],pred["xyz"]@ROT)
        data.update(epe=report["scores"][name]["epe"],digest=sha256_file(result/"prediction.npz"))
        np.savez(out/(stem+".npz"),**data)
        records[obj]=dict(engine="Warp + SOFA",profile=req["profile"],frames=len(data["frames"]),sha=data["digest"],epe=data["epe"])
    save(out/"clips.json",records)
    return records

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("prior","trial","assets","out"):parser.add_argument(key,type=Path)
    a=parser.parse_args()
    out=a.out.resolve()
    records=prepare(a.prior,a.trial,a.assets,out)
    with ThreadPoolExecutor(2) as pool:
        devices=list(pool.map(lambda k:render(out,records,k),["2","3"]))
    save(out/"devices.json",dict(zip(["2","3"],devices)))
    seal(out)
