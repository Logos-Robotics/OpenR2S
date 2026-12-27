"""Observation -> bounded public search -> evidence and model hypotheses -> sealed assets."""
from pathlib import Path
from datetime import datetime,timezone
from urllib.parse import urlparse,parse_qs
import base64
from r2s_core.contracts import read,save,need,verify,seal,digest,fields
from . import semvision,bottle

ROOT=Path(__file__).resolve().parents[2]
QUERIES={
 "plush":("Plushie",("plush",)),
 "pill_bottle":("granular damping partially filled container particles",("damping","granular")),
 "liquid":("sloshing liquid in a partially filled bottle",("slosh","liquid")),
 "tissue":("facial tissue paper compressibility",("tissue","compress")),
 "bag":("flexible packaging films deformation tensile",("packaging","film")),
 "cloth":("fabric drape bending stiffness",("drape","fabric")),
 "box":("cuboid rigid body rocking sliding friction",("rocking","sliding"))}
PRODUCTS={"jjfly":("pill_bottle","JJFLY XR MELATONIN TABLETS 25g packaging",("jjfly","melatonin","25")),
          "vinda":("tissue","维达 超韧 130抽 3层 纸面巾 规格",("维达","130","超韧"))}
HYPOTHESES={
 "plush":(["fiber_fill","pellet_fill","foam_insert"],["density","center_of_mass","joint_stiffness","damping","surface_friction","attachment_compliance"],["hang","lay_down","tail_pull","compression_release"]),
 "pill_bottle":(["empty","settled_tablets","moving_tablets"],["mass_kg","com_z_m","inertia_kg_m2","friction","particle_contact","impact_loss"],["low_push","high_push","release","shake"]),
 "liquid":(["empty","partial_liquid","full"],["mass_kg","fill_fraction","moving_com","viscosity","damping"],["tilt","shake","release"]),
 "tissue":(["stack_in_film","depleted_stack","rigid_carton"],["mass_kg","young_pa","beta_s","mu_board","mu_pad","seam","residual_strain"],["press_release","lift","slide"]),
 "cloth":(["flat","folded"],["areal_density","bending_stiffness","damping"],["drape","release"]),
 "box":(["solid","hollow","loose_load"],["mass_kg","com_z_m","inertia_kg_m2","friction"],["slide","tip"]),
 "bag":(["empty_film","granular_fill","liquid_fill"],["mass_kg","membrane_stiffness","fill_fraction","damping"],["squeeze","shake","tilt"]),
 "unknown":([],[],[])}


def lookup(label,product,online):
    """No user text, identifiers, filenames, frames, or geometry are sent to search."""
    if label=="unknown":return []
    query,tokens=QUERIES[label]
    jobs=[("crossref",query,tokens)]
    if product:
        kind,q,terms=PRODUCTS[product]
        need(label==kind,"product conflicts with observed class")
        jobs.append(("bing",q,terms))
    rows=[]
    for service,query,terms in jobs:
        row=dict(service=service,query=query,status="offline",hits=[],time_utc=datetime.now(timezone.utc).isoformat())
        rows.append(row)
        if not online:continue
        try:
            import requests
            if service=="crossref":
                r=requests.get("https://api.crossref.org/works",params={"query.title":query,"rows":4},timeout=12)
                r.raise_for_status()
                entries=[((z.get("title") or [""])[0],"https://doi.org/"+z["DOI"]) for z in r.json()["message"]["items"]]
            else:
                from bs4 import BeautifulSoup
                r=requests.get("https://www.bing.com/search",params={"q":query},timeout=12)
                r.raise_for_status()
                doc=BeautifulSoup(r.content,"html.parser")
                entries=[]
                for a in doc.select("li.b_algo h2 a[href]")[:10]:
                    url=a["href"]
                    addr=urlparse(url)
                    if addr.hostname=="www.bing.com":
                        u=parse_qs(addr.query).get("u",[""])[0]
                        if not u.startswith("a1"):continue
                        try:url=base64.urlsafe_b64decode(u[2:]+"===").decode()
                        except (ValueError,UnicodeError):continue
                    entries.append((a.get_text(" ",strip=True),url))
            row["screened"]=len(entries)
            for title,url in entries:
                if url.startswith("https://") and all(t in title.lower() for t in terms):
                    row["hits"].append(dict(title=title[:250],url=url,scope="mechanism_only" if service=="crossref" else "unverified_product_lead"))
            row["status"]="leads" if row["hits"] else "no_verified_match"
        except Exception as e:
            # Keep a failed search distinct from a valid search with no matches.
            row.update(status="unavailable",reason=type(e).__name__,hits=[])
    return rows


def plan(label,facts,web):
    forms,parameters,probes=HYPOTHESES[label]
    fill=facts.get("fill","unknown")
    need(fill in ("empty","stack","tablets","liquid","unknown"),"fill type")
    out=dict(category=label,possible_states=forms,affected_parameters=parameters,
             recommended_experiments=probes,status="needs_evidence",scenarios=[],
             reason="missing contents, ambiguous crop or no compatible asset generator",
             literature=[h["url"] for r in web for h in r["hits"] if h["scope"]=="mechanism_only"],
             evidence_policy="model votes and literature are priors; label net mass is not current fill",
             approved_writeback=False)
    if label=="pill_bottle" and fill in ("tablets","empty"):
        mass=facts.get("label_net_g")
        diameter=facts.get("diameter_mm",55.)
        if fill=="tablets" and mass is None:return out
        need(fill=="empty" or type(mass) in (float,int) and 0<mass<=30,"net contents in g")
        need(type(diameter) in (float,int) and 44<=diameter<=66,"diameter range")
        for state,g in ([("empty",0.)] if fill=="empty" else [("half",mass/2),("full",mass)]):
            args=dict(contents_g=g,diameter_mm=diameter)
            p=bottle.properties(**args)
            out["scenarios"].append(dict(state=state,config=args,mass=p["settled"],evidence="assumed",
               modes=["settled","loose"] if g else ["settled"]))
        out.update(status="candidate",route="bottle",reason="content type supplied separately; compare distribution under matched pushes",
                   size_source="supplied" if "diameter_mm" in facts else "nominal geometry",fit="response_rank")
    if label=="plush" and facts.get("structure")=="ring_tail_fish":
        out.update(status="candidate",route="plush",fit="compliant multibody",reason="reviewed ring, tail and front accessory, filling unknown",
            scenarios=[dict(state="nominal",evidence="assumed",config=dict(profile="ring_tail_fish"))])
    if label=="tissue" and fill=="stack":
        profile=read(ROOT/"docs/soft_profiles/tissue.json")
        out.update(status="candidate",route="deformable",reason="film and stack hypothesis, requires mechanical evidence before approval",
                   scenarios=[dict(state=profile["state"],profile=profile,evidence="assumed")],fit="Genesis compression and recovery")
    return out


def prepare(source,dest):
    source,dest=map(Path,(source,dest))
    cfg=read(source)
    fields(cfg,["train","holdout","weights","videos","facts","network"])
    facts=cfg["facts"]
    fields(facts,[],["fill","label_net_g","diameter_mm","product","structure"])
    need(type(cfg["network"])==bool and facts.get("product") in (None,*PRODUCTS),"public search settings")
    observed=semvision.recognize(cfg,source.parent)
    label=observed["label"]
    conflict=facts.get("product") and PRODUCTS[facts["product"]][0]!=label
    web=lookup(label,None if conflict else facts.get("product"),cfg["network"])
    decision=plan(label,facts,web)
    if conflict:decision.update(status="needs_evidence",reason="product and image disagree",scenarios=[])
    dest.mkdir(parents=True,exist_ok=False)
    for name,value in [("vision",observed),("facts",facts),("search",web),("plan",decision)]:
        save(dest/(name+".json"),value)
    meta=dict(stage="semantic",train=cfg["train"],holdout=cfg["holdout"],code=digest(__file__),
              vision=digest(semvision.__file__),profile=digest(ROOT/"docs/soft_profiles/tissue.json"),
              bottle=digest(bottle.__file__))
    return dict(anchor=seal(dest,meta),status=decision["status"],label=label,search=[r["status"] for r in web])


def build(folder,anchor,dest):
    folder,dest=map(Path,(folder,dest))
    meta=verify(folder,anchor)
    need(meta["stage"]=="semantic" and meta["code"]==digest(__file__) and meta["vision"]==digest(semvision.__file__)
         and meta["bottle"]==digest(bottle.__file__) and meta["profile"]==digest(ROOT/"docs/soft_profiles/tissue.json"),"version mismatch")
    decision=read(folder/"plan.json")
    need(decision["status"]=="candidate","more evidence required")
    label=read(folder/"vision.json")["label"]
    fresh=plan(label,read(folder/"facts.json"),read(folder/"search.json"))
    need(fresh["status"]=="candidate" and decision["route"]==fresh["route"],"inconsistent route")
    dest.mkdir(parents=True,exist_ok=False)
    cases=[]
    for job in fresh["scenarios"]:
        name=job["state"]
        cfg=dest/(name+".json")
        if fresh["route"]=="bottle":
            save(cfg,job["config"])
            bottle.asset(dest/name,cfg)
        elif fresh["route"]=="plush":
            from .plush import asset
            save(cfg,job["config"])
            asset(dest/name)
        else:
            from softlab.asset import create
            save(cfg,job["profile"])
            route=dest/"route.json"
            save(route,dict(label="deformable",basis="semantic hypothesis only",state=name,id=job["profile"]["id"]))
            create(cfg,dest/name,route=route)
        cases.append(name)
    info=dict(stage="semantic_build",plan=anchor,route=fresh["route"],cases=cases,fit=fresh["fit"],approved_writeback=False)
    save(dest/"models.json",info)
    return dict(anchor=seal(dest,info),**info)
