"""Bounded inversion models and candidate selection for vision-derived observations."""
import numpy as np

from r2s_core.contracts import fields, need
from r2s_fragments import clocks, number
from r2s_geometry_tools import vec
from r2s_physics_tools import evidence


def rank_simulation_candidates(r):
    q=r.q
    fields(q,["candidate_ids","train_observation","train_candidates","holdout_observation","holdout_candidates",
              "channel_scales","split_evidence"])
    ids=q["candidate_ids"]
    need(isinstance(ids,list) and 2<=len(ids)<=2000 and all(isinstance(v,str) and v.strip() for v in ids)
         and len(set(ids))==len(ids),"need unique candidate IDs")
    train=r.array(q["train_observation"]).astype(float)
    held=r.array(q["holdout_observation"]).astype(float)
    need(train.ndim==held.ndim==2 and train.shape[1]==held.shape[1] and 1<=train.shape[1]<=64 and
         len(train)>0 and len(held)>0 and np.isfinite(train).all() and np.isfinite(held).all(),"need finite N x C observations")
    ev=q["split_evidence"]
    need(isinstance(ev,str) and ev.strip(),"training and holdout provenance required")
    y=vec(r,q["train_candidates"],(len(ids),*train.shape),"training candidate forecasts")
    h=vec(r,q["holdout_candidates"],(len(ids),*held.shape),"holdout candidate forecasts")
    need(train.shape!=held.shape or not(np.array_equal(train,held) and np.array_equal(y,h)),"holdout repeats training")
    scale=vec(r,q["channel_scales"],(train.shape[1],),"channel scales")
    need((scale>0).all(),"channel scales must be positive")
    rms=np.sqrt(np.mean(((y-train)/scale)**2,axis=(1,2)))
    i=int(np.argmin(rms))
    hrms=np.sqrt(np.mean(((h[i]-held)/scale)**2))
    rank=np.argsort(rms,kind="stable")
    return dict(selected=ids[i],ranked_ids=[ids[j] for j in rank],training_rms=rms[i],heldout_rms=hrms,
                training_gap_to_second=rms[rank[1]]-rms[i],split_evidence=ev,
                scope="scores supplied forecasts; selection uses training only, no simulator or gradient invoked"),{
                    "train_rms_per_candidate.npy":rms}


def shear_wave_modulus(r):
    q=r.q
    fields(q,["distance_m","arrival_s","density_kg_m3","mode","evidence"])
    x=r.array(q["distance_m"]).astype(float)
    t=r.array(q["arrival_s"]).astype(float)
    rho=number(q["density_kg_m3"],.001,40000,"mass density")
    need(q["mode"]=="bulk_shear" and x.ndim==1 and six_or_more(x,t) and np.isfinite(t).all() and np.isfinite(x).all() and
         (np.diff(x)>0).all() and np.ptp(x)>1e-6,"need increasing distances along an identified bulk shear wave")
    A=np.c_[np.ones(len(x)),x]
    intercept,slowness=np.linalg.lstsq(A,t,rcond=None)[0]
    err=np.sqrt(np.mean((A@[intercept,slowness]-t)**2))
    need(slowness>0 and err<=.1*np.ptp(t),"arrival times inconsistent with the wave model")
    v=1/slowness
    need(.001<=v<=15000,"wave speed outside supported physical range")
    return dict(status="candidate",shear_modulus_pa=rho*v*v,wave_speed_m_s=v,arrival_rms_s=err,
                evidence=evidence(q),scope="homogeneous linear elastic bulk shear mode; not a surface, guided or dispersive wave"),{}


def six_or_more(a,b):
    return a.shape==b.shape and 6<=len(a)<=100000


def oscillatory_moduli(r):
    q=r.q
    fields(q,["time_s","shear_strain","shear_stress_pa","drive_hz","evidence"])
    t=clocks(r,q["time_s"],24)
    e=vec(r,q["shear_strain"],t.shape,"shear strain")
    s=vec(r,q["shear_stress_pa"],t.shape,"shear stress")
    dt=np.diff(t).mean()
    hz=number(q["drive_hz"],1e-4,.1/dt,"drive frequency")
    need(np.max(np.diff(t))*hz<=.12 and (t[-1]-t[0])*hz>=3,"need at least three cycles with sufficiently dense samples")
    ph=2*np.pi*hz*(t-t[0])
    A=np.c_[np.ones(len(t)),np.cos(ph),np.sin(ph)]
    coeff=np.linalg.lstsq(A,np.c_[e,s],rcond=None)[0]
    e0,s0=coeff[1]-1j*coeff[2]
    err=np.sqrt(np.mean((A@coeff-np.c_[e,s])**2,axis=0))
    need(1e-7<=abs(e0)<=.10 and abs(s0)>1e-8 and np.all(err<=.10*np.abs([e0,s0])),
         "records do not support small-amplitude single-frequency shear")
    G=s0/e0
    need(G.real>=0 and G.imag>=-1e-7*abs(G),"negative storage or loss modulus; confirm clocks and signs")
    return dict(status="candidate",storage_modulus_pa=G.real,loss_modulus_pa=max(0,G.imag),drive_hz=hz,
                apparent_loss_viscosity_pa_s=max(0,G.imag)/(2*np.pi*hz),evidence=evidence(q),
                scope="synchronized linear single-frequency shear; viscosity reported as loss modulus divided by angular frequency"),{}


def cantilever_bending_fit(r):
    q=r.q
    fields(q,["length_m","line_mass_kg_m","gravity_m_s2","tip_deflection_m","evidence"],
           ["end_force_n","width_m"])
    L=number(q["length_m"],1e-4,10,"free specimen length")
    m=number(q["line_mass_kg_m"],0,100,"known specimen linear mass")
    g=number(q["gravity_m_s2"],0,40,"gravity transverse to undeformed strip")
    z=number(q["tip_deflection_m"],1e-8,.1*L,"observed tip deflection")
    P=number(q.get("end_force_n",0),0,10000,"known end force in same direction")
    numerator=m*g*L**4/8+P*L**3/3
    need(numerator>0,"need calibrated nonzero gravitational or end load")
    out=dict(status="candidate",bending_rigidity_nm2=numerator/z,evidence=evidence(q),
             scope="small-deflection uniform cantilever strip with verified clamping and known transverse load")
    if "width_m" in q:
        out["bending_rigidity_per_width_nm"]=out["bending_rigidity_nm2"]/number(q["width_m"],1e-5,10,"strip width")
    return out,{}
