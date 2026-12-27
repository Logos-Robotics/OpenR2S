"""Equal weight per action. Training partition only, no deployment or distance tie-break."""
from pathlib import Path
from r2s_core.contracts import read,save,verify,need,fields,seal,digest
from . import trends as tr


def rank(protocol,reference,candidates):
    train=protocol["train"]
    held=protocol["holdout"]
    need(isinstance(train,list) and train and len(set(train))==len(train) and
         not set(train).intersection(held) and set(reference)==set(train),"training references only")
    need(len(candidates)>=2 and all(set(c)==set(train) for c in candidates.values()),"complete matched actions")
    rows={}
    for k,r in reference.items():
        fields(r,["action"],["reference","reference_tilt_deg","fps"])
        need(r["action"] in ("push","posture","shake","lift"),"choose a paired motion")
        tests={}
        for name,by_trial in candidates.items():
            pred=by_trial[k]
            fields(pred,[],["simulated","simulated_tilt_deg"])
            need(("reference" in r)==("simulated" in pred) and
                 ("reference_tilt_deg" in r)==("simulated_tilt_deg" in pred),"unpaired observations")
            tests[name]=tr.assess(dict(r,**pred))
        rows[k]=tests
    use=[k for k in train if not all(v["status"]=="unknown" for v in rows[k].values())]
    wins={name:sum(rows[k][name]["status"]=="pass" for k in use) for name in candidates}
    best=[k for k,v in wins.items() if v==max(wins.values())] if use else []
    result="insufficient" if len(use)<3 or not max(wins.values()) else "ambiguous" if len(best)!=1 else "candidate"
    return dict(status=result,eligible=use,passes=wins,best=best,
                proposal=best[0] if result=="candidate" else None,position_weight=0,
                rows=rows,writeback=False)


def run(folder,anchor,reference,dest):
    folder,reference,dest=map(Path,(folder,reference,dest))
    meta=verify(folder,anchor)
    need(meta["stage"]=="response_candidates","unsealed candidates")
    h=digest(reference)
    result=rank(meta,read(reference),read(folder/"predictions.json"))
    need(digest(reference)==h,"reference changed")
    dest.mkdir(parents=True,exist_ok=False)
    save(dest/"rank.json",result)
    key=seal(dest,dict(reference=h,candidates=anchor,metrics=digest(tr.__file__),code=digest(__file__)))
    return dict(anchor=key,proposal=result["proposal"],status=result["status"],passes=result["passes"])
