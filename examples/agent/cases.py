"""Prepare the two-object example or embed its independently fitted weights."""
from pathlib import Path
import argparse,json,hashlib

def read(p):
    return json.loads(p.read_text())

def save(p,data):
    with p.open("x") as f:json.dump(data,f,indent=2)

def make(root,out):
    out.mkdir(parents=True,exist_ok=False)
    records=[]
    train={}
    for i,obj in enumerate(["096-octopus","102-stress-ball"]):
        for e in (0,5,6,7,8,9):
            group="A" if e==0 else "B1" if e<7 else "B2"
            key="case_"+obj.replace("-","_")+"_"+str(e)
            target=root/"study"/group/obj/str(e)/"observations.npz"
            scene=root/"inputs"/obj/str(e)
            if not target.is_file() or not scene.is_dir():raise ValueError("Missing example input "+key)
            records.append(dict(id=key,split={"A":"fit","B1":"validation","B2":"test"}[group],assets=dict(scene=str(scene)),targets=dict(observed=str(target))))
            if e==0:
                for name,v in [("first","adaptive"),("second","sofa")]:
                    train[name+str(i)]=str(out/v/"cases"/key/"predict/output")
                train["target"+str(i)]=str(target)
    save(out/"dev.json",[r for r in records if r["split"]!="test"])
    save(out/"test.json",[r for r in records if r["split"]=="test"])
    save(out/"train-assets.json",train)

def apply(out):
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    plan=read(Path(__file__).with_name("mixed.json"))
    curve=[]
    for i,c in enumerate(x for x in read(out/"dev.json") if x["split"]=="fit"):
        fitted=read(out/"trained"/("fit"+str(i))/"result.json")
        if fitted["scene"]!=digest(Path(c["assets"]["scene"])/"manifest.json"):raise ValueError("Wrong training scene")
        step=read(out/"adaptive"/"cases"/c["id"]/"spacing/result.json")
        curve.append([step["spacing_m"],fitted["weight"]])
    next(n for n in plan['steps'] if n['id']=='weight')['inputs']['anchors']=curve
    plan["fit_digest"]=digest(out/"trained/manifest.json")
    save(out/"fitted.json",plan)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("prior",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--apply",action="store_true")
    a=parser.parse_args()
    if a.apply:apply(a.out.resolve())
    else:make(a.prior.resolve(),a.out.resolve())
