"""Bottle model in SI. The origin of the rigid body is the bottom centre.
Profile coordinates in this file are (radius, height) in nominal mm.
"""
from pathlib import Path
from math import pi, sin,cos,sqrt,atan2,degrees
import xml.etree.ElementTree as ET
import numpy as np
from r2s_core.contracts import need,read,save,seal,verify,digest

BODY=[(0,.88),(17,.88),(20,.7),(22,.12),(22.6,0),(24.2,0),(25,.20),
      (25.8,.62),(26.5,1.28),(27.05,2.14),(27.34,3.05),(27.42,4.2),
      (27.42,76.0),(27.36,77.5),(27.12,78.85),(26.62,80.05),(25.91,81.1),
      (25.0,82.1),(23.88,82.89),(22.5,83.49),(20.78,83.91),(19.82,84.15),
      (19.38,84.61),(19.22,85.18),(19.22,92.5),(17.9,92.5),(17.9,85.1),
      (18.18,84.02),(18.92,83.21),(20.15,82.85),(22.11,82.32),(23.36,81.74),
      (24.3,81.04),(25.12,80.05),(25.78,78.85),(26.16,77.52),(26.34,76.),
      (26.34,4.2),(26.21,3.46),(25.98,2.94),(25.42,2.48),(24.4,2.29),(0,2.29),(0,.88)]
COLLAR=[(19.22,85.9),(20.25,85.9),(20.63,86.08),(20.63,86.68),(20.2,86.9),(19.22,86.9),(19.22,85.9)]
SEAL=[(19.35,87.2),(21.35,87.2),(21.72,87.55),(21.72,90.1),(21.25,90.45),(19.35,90.45),(19.35,87.2)]
CAP=[(19.73,90.72),(21.77,90.72),(22.14,90.95),(22.24,91.45),(22.24,106.30),
     (22.08,106.75),(21.70,107.08),(21.2,107.25),(0,107.25),(0,105.57),
     (19.73,105.57),(19.73,90.72)]
LABEL=[(27.5,6.25),(27.5,76.)]
PARTS={"shell":BODY,"collar":COLLAR,"tamper_band":SEAL,"lid":CAP,"label":LABEL}
HEIGHT=107.25
G=9.80665
DEFAULT=dict(diameter_mm=55.,contents_g=25.,bulk_g_cm3=.65,shell_g_cm3=.95,cap_g_cm3=.91,
             label_g_cm3=1.12,package_g=None,board_mu=.36)
POLICY="settled-tablets-v1"


def ring(r,inner,h,z,m):
    """Uniform annulus about z, SI on output."""
    r,ri,h,z=np.array([r,inner,h,z])*.001
    mass=m*.001
    return mass,z,mass*((r*r+ri*ri)/4+h*h/12),mass*(r*r+ri*ri)/2


def integrate(profile,density,scale):
    # Signed radial strips. Oriented interior surfaces subtract the air cavity.
    rows=[]
    nodes,weights=np.polynomial.legendre.leggauss(4)
    for (r0,z0),(r1,z1) in zip(profile,profile[1:]):
        if z0==z1:continue
        for x,w in zip((nodes+1)/2,weights/2):
            z=(z0+x*(z1-z0))*scale
            r=(r0+x*(r1-r0))*scale
            mass=pi*r*r*(z1-z0)*scale*density*w/1000
            rows.append(ring(r,0,0,z,mass))
    return combine(rows)


def combine(rows):
    a=np.array(rows)
    m,z,ix,iz=a.T
    mass=m.sum()
    need(mass>0,"mass must be positive")
    height=m@z/mass
    return np.array([mass,height,ix.sum()+m@((z-height)**2),iz.sum()])


def properties(**config):
    need(not set(config)-DEFAULT.keys(),"unknown bottle option")
    p=dict(DEFAULT,**config)
    s=p["diameter_mm"]/55.
    need(.8<=s<=1.2 and 0<=p["contents_g"]<=30 and .32<=p["bulk_g_cm3"]<=1.4 and
         .04<=p["board_mu"]<=1.3 and all(.4<p[k]<2 for k in ("shell_g_cm3","cap_g_cm3","label_g_cm3")),"invalid assumptions")
    parts={name:integrate(shape,p["shell_g_cm3" if name in ("shell","collar") else "cap_g_cm3"],s)
           for name,shape in PARTS.items() if name!="label"}
    parts["label"]=integrate([*LABEL,(27.42,76.),(27.42,6.25),(27.5,6.25)],p["label_g_cm3"],s)
    # Small flutes modelled as the volume fraction of an annulus.
    parts["fluting"]=integrate([(22.24,91.5),(22.64,91.5),(22.64,106.3),(22.24,106.3),(22.24,91.5)],
                               p["cap_g_cm3"]*.26,s)
    if p["package_g"] is not None:
        need(5<=p["package_g"]<=120,"package_g is the empty bottle plus cap")
        factor=p["package_g"]*.001/combine(list(parts.values()))[0]
        for z in parts.values():z[[0,2,3]]*=factor
    shell=combine(list(parts.values()))
    fill=p["contents_g"]*1000/(p["bulk_g_cm3"]*pi*(25.6*s)**2)
    need(fill<72*s,"contents would overflow the cavity")
    parts["tablets"]=ring(25.6*s,0,fill,2.29*s+fill/2,p["contents_g"])
    mix=combine(list(parts.values()))
    def row(z):
        m,h,ix,iz=z
        return dict(mass_kg=m,com_m=[0.,0.,h],inertia_kg_m2=[ix,ix,iz])
    return dict(version=POLICY,assumptions=p,diameter_m=.055*s,height_m=.10725*s,
           fill_height_m=fill*.001,settled=row(mix),empty=row(shell),parts={k:row(v) for k,v in parts.items()},
           static_tip_deg=degrees(atan2(24.2*s,mix[1]*1000)),
           note="Estimated settled upright mass distribution. Label net mass is a full-fill scenario, not a measurement.")


def fmt(v):
    return " ".join(f"{x:.12g}" for x in v)


def lathe(path,profile,scale,fluted=False,sides=128):
    """Welded rings and separate texture coordinates at the seam. Z up, front faces -Y."""
    n=360 if fluted else sides
    lines=["# SI metres. Local origin at centre of base."]
    rings=[]
    total=0
    for j,(r,z) in enumerate(profile):
        ring_ids=[]
        for i in range(n if r else 1):
            phi=2*pi*(i/n-.5)
            extra=0.
            if fluted and r>22.2:
                extra=(.4,.32,.055,0.,0.,0.,0.,0.,.055,.32)[i%10]
            xyz=np.array([sin(phi)*(r+extra),-cos(phi)*(r+extra),z])*(scale*.001)
            lines.append("v "+fmt(xyz))
            total+=1
            ring_ids.append(total)
        rings.append(ring_ids)
    for j in range(len(profile)):
        for i in range(n+1):lines.append(f"vt {i/n:.8f} {j/(len(profile)-1):.8f}")
    for j in range(len(profile)-1):
        for i in range(n):
            indices=[]
            for h,k in [(j,i),(j,i+1),(j+1,i+1),(j+1,i)]:
                idx=rings[h][k%len(rings[h])]
                if not indices or indices[-1][0]!=idx:indices.append((idx,h*(n+1)+k+1))
            if indices[0][0]==indices[-1][0]:indices.pop()
            for l in range(1,len(indices)-1):
                lines.append("f "+" ".join(f"{v}/{t}" for v,t in [indices[0],indices[l],indices[l+1]]))
    Path(path).write_text("\n".join(lines)+"\n",encoding="ascii")


def mjcf(params,mode="settled",visual=False,hz=2000):
    """The same collision skin and friction for matched COM experiments."""
    need(mode in ("settled","center","loose") and hz in (1000,2000,4000),"invalid motion model")
    a=params["assumptions"]
    s=a["diameter_mm"]/55.
    mm=.001*s
    prop=params["empty" if mode=="loose" else "settled"]
    z=prop["com_m"][2] if mode!="center" else params["height_m"]*.5
    # In center mode hold total mass and principal inertia fixed to isolate COM.
    root=ET.Element("mujoco",model="R2S_TabletBottle_"+mode)
    add=ET.SubElement
    add(root,"compiler",angle="radian",inertiafromgeom="false",autolimits="true")
    add(root,"option",gravity="0 0 -9.80665",timestep=str(1./hz),cone="elliptic",iterations="80",tolerance="1e-10")
    vis=add(root,"visual")
    add(vis,"global",offwidth="1280",offheight="960")
    add(vis,"quality",shadowsize="2048",offsamples="4")
    add(vis,"map",znear=".015",zfar="10",shadowscale="1.8")
    add(vis,"headlight",ambient=".32 .32 .33",diffuse=".29 .29 .29",specular=".12 .12 .12")
    add(root,"statistic",center="0 0 .06",extent=".34")
    asset=add(root,"asset")
    world=add(root,"worldbody")
    add(world,"light",pos="-.25 -.25 .64",dir=".28 .27 -1",diffuse=".66 .64 .62",specular=".32 .32 .32",directional="true")
    add(world,"light",pos=".3 .05 .42",dir="-.42 -.2 -1",diffuse=".28 .26 .25",castshadow="false")
    exterior=dict(contype="1",conaffinity="1",friction=fmt([a["board_mu"],.0005,.00012]),
                  solref=".003 1",solimp=".94 .99 .0005",condim="4")
    if visual:
        add(asset,"texture",name="oak",type="2d",file="oak.png")
        add(asset,"material",name="board",texture="oak",texrepeat="2 3",texuniform="true",specular=".08",shininess=".28")
        ground=dict(material="board")
    else:ground=dict(rgba=".66 .45 .3 1")
    add(world,"geom",name="table",type="plane",size="1 1 .01",**ground,**exterior)
    body=add(world,"body",name="bottle",pos="0 0 0")
    add(body,"freejoint",name="bottle_free")
    add(body,"inertial",pos=fmt([0,0,z]),mass=str(prop["mass_kg"]),diaginertia=fmt(prop["inertia_kg_m2"]))
    if visual:
        add(asset,"texture",name="print",file="label.png",type="2d")
        add(asset,"material",name="wrap",texture="print",specular=".13",shininess=".35")
        add(asset,"material",name="polymer",rgba=".94 .93 .9 1",specular=".26",shininess=".38")
        for name in PARTS:
            add(asset,"mesh",name=name,file=name+".obj",inertia="shell")
            add(body,"geom",type="mesh",mesh=name,material="wrap" if name=="label" else "polymer",
                contype="0",conaffinity="0",group="2",name=name+"_visual")
    # Convex hulls include the rounded shoulder and heel. The neck is not filled out to cap width.
    for name,prof in [("outer",BODY[3:22]),("neck",[(19.3,84),(19.3,91)]),
                      ("cap",[(21.5,87.2),(22.5,91.5),(22.5,106),(21.2,107.25)])]:
        hull=[[mm*r*cos(i*pi/24),mm*r*sin(i*pi/24),mm*z0] for r,z0 in prof for i in range(48)]
        add(asset,"mesh",name=name+"_hull",vertex=fmt(np.ravel(hull)))
        add(body,"geom",name=name+"_contact",type="mesh",mesh=name+"_hull",group="3",
            rgba="0 0 0 0" if visual else (".16 .13 .23 1" if name=="outer" else ".95 .95 .94 1"),**exterior)
    if mode=="loose":
        need(a["contents_g"]>0,"loose load must be positive")
        interior=dict(contype="2",conaffinity="4",group="4",rgba="0 0 0 0",friction=".38 .0001 .00001",
                      solref=".003 1",solimp=".91 .98 .0005")
        for i in range(16):
            ang=2*pi*i/16
            add(body,"geom",type="box",pos=fmt([27.05*mm*cos(ang),27.05*mm*sin(ang),42*mm]),
                size=fmt([.98*mm,5.6*mm,41*mm]),euler=fmt([0,0,ang]),**interior)
        for h in [1.29,83.]:
            add(body,"geom",type="cylinder",pos=fmt([0,0,h*mm]),size=fmt([27*mm,mm]),**interior)
        # Coarse mass parcels; their number is independent of the actual pill count.
        centers=[(9.7*(i+j*.5),9.7*j*sqrt(3)/2) for i in range(-2,3) for j in range(-2,3) if abs(i+j)<=2]
        count=max(1,round(38*a["contents_g"]/25.))
        each=a["contents_g"]*.001/count
        radius=4.65*mm
        centers.sort(key=lambda v:v[0]**2+v[1]**2)
        for i in range(count):
            x,y=centers[i%19]
            ball=add(world,"body",name="parcel_"+str(i),pos=fmt(np.array([x,y,7.04+9.5*(i//19)])*mm))
            add(ball,"freejoint")
            add(ball,"inertial",pos="0 0 0",mass=str(each),diaginertia=fmt([.4*each*radius**2]*3))
            add(ball,"geom",type="sphere",size=str(radius),group="5",rgba=".96 .81 .58 1",
                contype="4",conaffinity="6",friction=".30 .0001 .00001",solref=".003 1")
    ET.indent(root)
    return ET.tostring(root,encoding="unicode")


def asset(dest,config=None):
    from .surface import paint
    dest=Path(dest)
    p=properties(**(read(config) if config else {}))
    dest.mkdir(exist_ok=False,parents=True)
    save(dest/"properties.json",p)
    paint(dest)
    for name,shape in PARTS.items():
        lathe(dest/(name+".obj"),shape,p["diameter_m"]/.055,name=="lid")
    for mode in ("settled","center","loose"):
        if mode=="loose" and not p["assumptions"]["contents_g"]:continue
        (dest/(mode+".xml")).write_text(mjcf(p,mode,True),encoding="utf-8")
    print(p["settled"],flush=True)
    print(seal(dest,dict(code=digest(__file__),painter=digest(Path(__file__).with_name("surface.py")))))
