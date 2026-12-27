"""Ring-tail plush profile. Lengths in mm and masses in g at the builder boundary."""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from r2s_core.contracts import save,digest,need
import math

COLORS=dict(pearl='DBDEDB',slate='8C9CA8',flipper='96A5AF',inner='6E7B84',belly='B5BFC3',
            ink='251F20',mouth='652F2D',fish='A2C2D3',gold='D7AD50',glint='FFFFFF')
DEFAULT=dict(mu=.50,flex=1.,loss=1.,hz=1200)
# A 25 mm ring is a working scale, not a measured reference.
SCALE=dict(ring_outer_mm=25,head_width_mm=56,standing_mm=103,tail_mm=55,assumed=True)
def fmt(seq):
    return " ".join(f"{float(x):.10g}" for x in seq)
def m(v):return fmt(np.array(v)*.001)
def body(parent,name,xyz):
    return ET.SubElement(parent,"body",name=name,pos=m(xyz))
def ball(b,name,k,d,angle,flex,loss):
    ET.SubElement(b,"joint",name=name,type="ball",stiffness=str(k*flex),damping=str(d*loss),
                  limited="true",range="0 "+str(angle),solreflimit=".005 1")
def oval(b,name,color,p,r,g=0,rot=(0,0,0)):
    a=dict(type="ellipsoid",pos=m(p),size=m(r),euler=fmt(rot),mass=str(g/1000),material=color,name=name)
    if not g:a.update(contype="0",conaffinity="0",group="2")
    ET.SubElement(b,"geom",**a)
def line(b,name,color,a,z,r,g=0):
    kw=dict(name=name,type="capsule",fromto=m([*a,*z]),size=str(r*.001),mass=str(g*.001),material=color)
    if not g:kw.update(contype="0",conaffinity="0",group="2")
    ET.SubElement(b,"geom",**kw)

def xml(mu=.50,flex=1.,loss=1.,hz=1200):
    need(.05<=mu<=2 and .05<=flex<=8 and .05<=loss<=8 and hz in (600,1200,2400),"plush domain")
    root=ET.Element("mujoco",model="plush_ring_tail")
    E=ET.SubElement
    E(root,"compiler",angle="degree",inertiafromgeom="true")
    E(root,"option",timestep=str(1/hz),integrator="implicitfast",cone="elliptic",iterations="50",gravity="0 0 -9.81")
    base=E(root,"default")
    E(base,"geom",contype="1",conaffinity="2",friction=f"{mu} .0006 .00008",condim="4",solref=".008 1",solimp=".80 .97 .001")
    asset=E(root,"asset")
    for k,color in COLORS.items():
        E(asset,"material",name=k,rgba=fmt([*(np.array(list(bytes.fromhex(color)))/255),1]),
          specular=".75" if k in ("ink","gold") else ".12",shininess=".48" if k=="gold" else ".22")
    E(asset,"material",name="wood",rgba=".74 .56 .39 1",specular=".1")
    w=E(root,"worldbody")
    E(w,"light",pos="-.3 -.45 .75",dir=".2 .25 -1",diffuse=".8 .8 .8")
    E(w,"geom",name="board",type="plane",size="1 1 .01",material="wood",contype="2",conaffinity="1")
    base=body(w,"torso",(0,0,34))
    E(base,"freejoint",name="root")
    oval(base,"coat","slate",(0,2,2),(26,21,30),10)
    oval(base,"bib","belly",(0,-12,0),(19,11,23))
    for i in [-1,1]:
        oval(base,"foot"+str(i),"slate",(i*17,-2,-21),(11.2,16,13),1.65,(12,10*i,0))
        oval(base,"heel"+str(i),"slate",(i*17,5,-24),(9,8,10),.35)
        arm=body(base,"arm"+str(i),(i*19,-6,15))
        ball(arm,"shoulder"+str(i),.007,.00012,38,flex,loss)
        oval(arm,"paw"+str(i),"flipper",(-i*1.8,-12,-9),(9.4,11,16.2),1.75,(-44,18*i,0))
    neck=body(base,"neck",(0,0,19))
    E(neck,"joint",name="squish",type="slide",axis="0 0 1",limited="true",range="-.012 .004",stiffness=str(100*flex),damping=str(.9*loss))
    oval(neck,"collar","slate",(0,0,1),(15,13,10),1)
    head=body(neck,"head",(0,0,0))
    ball(head,"nod",.019,.00035,33,flex,loss)
    oval(head,"face","pearl",(0,-3,25),(28,24,25),8.5)
    for i in (-1,1):
        oval(head,"ear"+str(i),"inner",(26*i,-1,29),(6,4,9),.25,(14,-26*i,4))
        oval(head,"eye"+str(i),"ink",(11.3*i,-24.7,22),(1.65,1.35,2.05))
        oval(head,"spark"+str(i),"glint",(11.3*i-.5,-25.99,22.6),(.42,.32,.42))
    oval(head,"nose","ink",(0,-26.35,18),(3.65,2.0,2.65))
    line(head,"mouth","mouth",(0,-24.9,16),(0,-23.8,13.5),.65)
    oval(base,"catch","fish",(0,-23,2),(10.6,8,16),1.8,(6,6,0))
    for i in (-1,1):
        oval(base,"fin"+str(i),"fish",(5*i,-23,-13),(4,4,6),0,(0,-i*39,0))
        oval(base,"dot"+str(i),"ink",(4.8*i,-30.6,9),(1,1.25,1.45))
    for j in range(2):
        for i in (-1,1):
            line(base,"stripe"+str(j)+"_"+str(i),"ink",(0,-31.1,3-4*j),(i*7,-29.2,4-4*j),.65)
    tail=body(base,"tail",(0,16,-15))
    ball(tail,"tailbase",.0024,.000075,72,flex,loss)
    oval(tail,"tail_root","slate",(0,12,-3),(9.2,16,9.2),1.5,(-14,0,0))
    tip=body(tail,"tip",(0,22,-6))
    ball(tip,"tailbend",.0016,.000042,60,flex,loss)
    oval(tip,"brush","flipper",(0,14,0),(11,19,11),2)
    E(tip,"site",name="tail_handle",pos=m([0,18,0]),size=".001",rgba="0 0 0 0")
    strap=body(head,"strap",(0,-3,49))
    ball(strap,"tether",.000012,.000007,168,1,1)
    line(strap,"chain","gold",(0,0,0),(0,0,14),.76,.6)
    for j in range(4):
        oval(strap,"chainlink"+str(j),"gold",(0,0,2+3.4*j),(1.6,.88,1.39))
    ring=body(strap,"ring",(0,0,14))
    ball(ring,"swivel",.000012,.000004,168,1,1)
    def circle(i):return [11.5*math.sin(i*math.pi/10),0,11.5*(1-math.cos(i*math.pi/10))]
    for i in range(20):line(ring,"ring"+str(i),"gold",circle(i),circle(i+1),1.,.105)
    E(ring,"site",name="handle",pos=m([0,0,23]),size=".001",rgba="0 0 0 0")
    # Ring rests against the head. Other fabric segments use angular limits.
    head.find("geom[@name='face']").attrib.update(contype="5",conaffinity="10")
    for link in ring.findall("geom"):link.attrib.update(contype="9",conaffinity="6")
    ET.indent(root)
    return ET.tostring(root,encoding="unicode")

def asset(folder):
    import mujoco as mj
    d=Path(folder)
    d.mkdir(exist_ok=False,parents=True)
    path=d/"plush.xml"
    path.write_bytes(xml().encode())
    model=mj.MjModel.from_xml_path(str(path))
    info=dict(scale=SCALE,assumptions=DEFAULT,nominal_g=1000*model.body_mass.sum(),dofs=model.nv,
              solver=mj.__version__,source=digest(__file__),xml=digest(path),writeback=False,
              limits="articulated compliance, no volumetric strain, internal contact only on ring and head")
    save(d/"profile.json",info)
    return info
