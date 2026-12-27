"""Parametric loft of the observed die-cast. All construction units mm."""
import numpy as np, math, json
from pathlib import Path
from scipy.interpolate import CubicSpline,PchipInterpolator
from collections import defaultdict
cfg=json.loads(Path(__file__).with_name('design.json').read_text(encoding='utf8'))
PI=math.pi
A=np.asarray
lin=np.linspace
cos,sin=math.cos,math.sin
F=cfg['wheelbase_mm']/2+1.65
B=F-cfg['wheelbase_mm']
R=cfg['tire_radius_mm'];T=cfg['track_mm']/2
scale=A([cfg['length_mm']/133.75,cfg['body_width_mm']/55,cfg['length_mm']/133.75])
parts={'Frame':(0,0,0),'Tailgate':(-24.5,0,37.61),'Lamp_L':(48,18.1,22.4),'Lamp_R':(48,-18.1,22.4)}
for x,end in [(F,'F'),(B,'R')]:
 for side,sg in [('L',1),('R',-1)]:parts['Wheel_'+end+side]=(x,sg*T,R)
# base color (sRGB), metallic, roughness, clearcoat
colors={
'Sunburst':('FFCB01',.12,.226,.27),'Lip':('E89C00',.23,.25,.32),'Panel':('503319',.2,.4,0),
'Black':('101117',.08,.36,0),'Void':('08090C',0,.68,0),'Rubber':('202127',0,.56,0),
'Tread':('25262A',.04,.48,0),'Satin':('34353D',.38,.35,0),'Silver':('E2E4E7',.79,.185,.28),
'Chrome':('CFDBE6',.92,.11,.48),'Gunmetal':('787C84',.68,.28,.1),'Red':('BD121E',.24,.24,.35),
'Glass':('101824',.30,.125,.68),'Border':('090A10',.17,.22,.42),'Lens':('465663',.52,.12,.68),
'Wine':('4D0B15',.33,.19,.58),'Amber':('FF6012',.32,.23,.45),'White':('EAEDE8',.12,.35,.08),
'Ink':('17272B',.2,.27,.18),'Green':('208767',.1,.5,0),'Marker':('DA2823',.23,.21,.35)}
# Merge by rigid link, subassembly and material. Shared vertices inside each patch.
geo=defaultdict(lambda:[[],[]])
link='Frame'
def mesh(name,m,v,f,smooth=True):
 a,b=geo[(link,name,m,smooth)]
 k=len(a);a.extend(v);b.extend([tuple(i+k for i in row) for row in f])
def grid(n,m,rows,flip=False,closed=False,smooth=True):
 v=np.asarray(rows,float);h,w=v.shape[:2];f=[]
 for i in range(h-1):
  for j in range(w if closed else w-1):
   p=i*w+j;q=i*w+(j+1)%w
   f.append((p,q,q+w,p+w)[::(-1 if flip else 1)])
 mesh(n,m,v.reshape(-1,3),f,smooth)
def patch(n,m,X,Y,func,flip=False):
 grid(n,m,[[func(x,y) for y in Y] for x in X],flip)
def unit(x):return A(x)/max(1e-12,np.linalg.norm(x))
def axes(d):
 d=unit(d);a=unit(np.cross(d,(0,0,1) if abs(d[2])<.85 else (1,0,0)))
 return a,np.cross(d,a),d
def lathe(n,m,o,d,rz,N=48,ang0=0):
 a,b,d=axes(d)
 ray=np.cos(lin(0,2*PI,N,endpoint=False)+ang0)[:,None]*a+np.sin(lin(0,2*PI,N,endpoint=False)+ang0)[:,None]*b
 grid(n,m,[A(o)+r*ray+z*d for r,z in rz],closed=True)
def cyl(n,m,o,d,r,h,N=32,e=.05):
 e=min(r*.4,h*.39,e);q=h*.5
 lathe(n,m,o,d,[(.002,-q),(r-e,-q),(r,-q+e),(r,q-e),(r-e,q),(.002,q)],N)
def ring(n,m,o,d,r,t,N=48,K=8):
 lathe(n,m,o,d,[(r+t*cos(v),t*sin(v)) for v in lin(0,2*PI,K+1)],N)
def ball(n,m,o,d,N=32):
 patch(n,m,lin(-1.569,1.569,17),lin(0,PI*2,N+1),lambda u,v:A(o)+d*A([cos(u)*cos(v),cos(u)*sin(v),sin(u)]))
def tube(n,m,pts,r=.12,k=7,loop=False):
 p=A(pts,float)
 if loop:p=np.vstack([p,p[:1]])
 tx=np.gradient(p,axis=0);rows=[];a=axes(tx[0])[0]
 for v,d in zip(p,tx):
  b=unit(np.cross(d,a));a=unit(np.cross(b,d));rows.append([v+r*(a*cos(t)+b*sin(t)) for t in lin(0,2*PI,k,endpoint=False)])
 grid(n,m,rows,closed=True)
def spline(p,N=64,loop=False):
 p=A(p)
 if loop:p=np.vstack([p,p[:1]])
 s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
 return CubicSpline(s,p,bc_type='periodic' if loop else 'natural')(lin(0,s[-1],N,endpoint=not loop))
def box(n,m,c,size,basis=np.eye(3)):
 x,y,z=A(size)*.5
 mesh(n,m,A(c)+A([[i*x,j*y,k*z] for k in [-1,1] for j in [-1,1] for i in [-1,1]])@A(basis),[(0,2,3,1),(4,5,7,6),(0,1,5,4),(1,3,7,5),(3,2,6,7),(2,0,4,6)],False)
def extrude(n,m,pts,vec):
 p=A(pts);k=len(p);v=np.vstack([p,p+A(vec)]);f=[tuple(reversed(range(k))),tuple(range(k,2*k))]
 for i in range(k):
  j=(i+1)%k;f.append((i,j,j+k,i+k))
 mesh(n,m,v,f,False)
def ellipse(n,m,func,rx,ry,e=1,count=60):
 def powr(t):return math.copysign(abs(t)**e,t)
 a=lin(0,2*PI,count,endpoint=False)
 grid(n,m,[[func(rx*powr(cos(t))*r,ry*powr(sin(t))*r) for t in a] for r in [.002,.32,.68,.86,1]],closed=True)
# x, half-beam, hood/deck centre, shoulder, base height. Tight corner radii at bumper returns.
station=A([[-66.875,20.1,24.3,22.1,8.4],[-65,23,25.3,23.0,6.8],[-61,25.25,25.9,24.1,6.1],
[-54,26.55,26.1,24.9,5.3],[-44,27.32,26.15,25.5,3.7],[-36,27.5,26.2,25.7,3.65],[-26,26.85,26.1,25.45,3.9],
[-14,26,25.7,24.65,4.55],[0,25.82,25.35,24.2,4.75],[15,26.28,25.16,23.98,4.5],
[25,26.98,24.96,24.35,3.9],[37,27.5,24.3,24.25,3.9],[45,27.28,23.62,23.45,4.1],
[53,26.52,22.7,21.9,4.15],[59,25.5,21.3,20,4.1],[63,24.3,19.55,18.2,4.15],[65,22.8,17.6,16.5,4.5],[66.875,18.4,14.7,14.05,5.0]])
beam=CubicSpline(station[:,0],station[:,1:])
def surf(x,u): # normalized lateral coordinate from crown to rocker
 w,z,e,low=beam(x)
 s=1 if u>=0 else -1;u=abs(u)
 if u<=1:
  y=.877*w*u;z=z+(e-z)*(.57*u*u+.43*u**6)+(.61*math.exp(-((x-38)/24)**2)+.24)*u**4*(1-u**12)
 else:
  f=u-1
  y=w*(.877+.123*math.sin(min(1,f/.36)*PI*.5)**.79-.054*max(0,(f-.5)/.5)**1.45)
  z=e-(e-low)*(.03*f+.97*f**1.32)
  y+=.34*math.sin(f*PI*2.65)*math.sin(f*PI)*math.exp(-((x+2)/29)**6)
 return A([x,s*y,z])
def skin(x,u,dz=0):return surf(x,u)+[0,0,dz]
def side(x,z,s,offset=0):
 w,h,e,l=beam(x);r=max(0,min(1,(e-z)/(e-l)));a=r**.756
 for _ in range(3):a=max(.0001,(max(.00001,r-.03*a)/.97)**(1/1.32))
 return A([x,s*(abs(surf(x,1+a)[1])+offset),z])
def endcap(x,u,v):
 p=surf(x,u);return p+[0,0,(beam(x)[3]-p[2])*v]
def arch(x):
 t=min(abs(x-F),abs(x-B));rad=11.55
 return R+math.sqrt(max(0,rad**2-t**2)) if t<=rad else 0
def body():
 global link
 # Wheel cutouts are explicit open arches, with return lips and separate wheelhouse walls.
 X=np.unique(np.round(np.r_[lin(-66.875,66.875,275),lin(-66.875,-62,20),lin(62,66.875,20),-59.6,-24,46.9,61.5,*[o+sg*11.55 for o in [F,B] for sg in [-1,1]]],6))
 for sg in [-1,1]:
  for a,b,c,d in [(-66.875,-59.6,0,1),(-59.6,-24,.972,1),(-24,46.9,0,1),(46.9,61.5,0,.531),(46.9,61.5,.99,1),(61.5,66.875,0,1)]:
   patch('Deck','Sunburst',X[(X>=a)&(X<=b)],sg*lin(c,d,max(6,round(41*(d-c)))),surf,sg>0)
  rows=[]
  for x in X:
   stop=arch(x)
   if stop==0:u=2
   else:
    _,_,e,l=beam(x);u=1+max(.001,(e-stop)/(e-l))**.755
   rows.append([surf(x,sg*h) for h in lin(1,u,32)])
  grid('Quarter panels','Sunburst',rows,sg>0)
  for o in [B,F]:
   c=[side(o+11.55,z,sg) for z in lin(4.2,R,6,endpoint=False)]
   c+=[side(o+11.55*cos(a),R+11.55*sin(a),sg) for a in lin(0,PI,89)]
   c+=[side(o-11.55,z,sg) for z in lin(R-.2,4.2,6)]
   tube('Wheel arch','Sunburst',c,.24)
   grid('Inner lip','Lip',[c,A(c)-[0,sg*.68,0]])
   grid('Wheelhouse','Void',[A(c)-[0,sg*.68,0],A(c)-[0,sg*10,0]])
   cyl('Wheel well','Void',(o,sg*16.85,11.5),(0,1,0),10.95,.65,56)
  # Shut lines follow surface, from the glass down the door and back to belt.
  path=spline([(-24,24),(-23.25,20),(-21,15.1),(-17.5,12),(-11,9.45),(-3,8.2),(15,8.15),(20,8.5),(20.65,11),(20.5,17),(20.2,21),(18,23.8)],96)
  tube('Door cut','Panel',[side(x,z,sg,.01) for x,z in path],.148)
  tube('Shoulder','Lip',[side(x,18.4+.017*x,sg,.018) for x in lin(-23,27,70)],.072)
  tube('Sill','Lip',[side(x,5.1+(1-(x/26)**2)*.41,sg,.02) for x in lin(-24.6,26.4,55)],.22)
  tube('Mirror rail','Panel',[skin(x,sg*.925,.035) for x in lin(19,47.46,60)], .145)
  tube('Door cut','Panel',[surf(-24,sg*u) for u in lin(.91,1.15,14)],.14)
  vent=spline([(24.7,16.1),(26.8,15.7),(26.4,13.5),(24.7,11),(21.2,11.1),(23.1,12.4)],42,True)
  tube('Brake vent','Panel',[side(x,z,sg,.035) for x,z in vent],.145,7,True)
  tube('Brake vent','Lip',[side(x,z,sg,.1) for x,z in spline([(22,11.5),(24,12.6),(25.25,15.3)])],.35)
  tube('Intake','Black',[side(x,z,sg,.14) for x,z in spline([(23.7,11.85),(25,13.05),(26.1,15.3)])],.22)
  for x,z,r in [(25.7,18.55,1.6),(55.3,12.7,2.35),(-56.8,11.6,2.28)]:
   for col,h,off in [('Panel',.76,.08),('Amber',.55,.17)]:
    ellipse('Repeater',col,lambda a,b:side(x+a,z+b,sg,off),r,h,.75)
  if sg==1:
   tube('Filler','Panel',[side(-51.3+2.62*cos(t),19.4+2.58*sin(t),sg,.08) for t in lin(0,2*PI,55)],.16)
  # Front and rear returns cap both the narrow deck end and the shoulder.
  for x in [-66.875,66.875]:
   Y=sg*lin(0,1,41)
   patch('End panels','Sunburst',Y,lin(0,1,8),lambda u,v:endcap(x,u,v),sg*x>0)
   patch('Bumper corners','Sunburst',lin(1,2,33),lin(0,1,7),lambda u,v:surf(x,sg*u)*(1-v)+endcap(x,sg,(u-1)**1.32)*v)
  tube('Front skirt','Lip',[side(x,5.1,sg) for x in lin(53.1,66.875,48)],.45)
  tube('Hood shut','Panel',[skin(59+2.45*(1-(u/.56)**2),u*sg,.05) for u in lin(0,.56,38)],.16)
  tube('Apron shut','Panel',[surf(61,sg*u) for u in lin(.985,1.51,26)],.11)
  # Mirrors: molded curved stalk, gloss housing, bright rear face
  tube('Mirror foot','Border',spline([(5.7,sg*21.6,25.3),(5.4,sg*23.3,25.9),(4.6,sg*24.85,27.5)],15),.75,11)
  ball('Mirror','Border',(4.6,sg*24.85,27.56),(2.55,2.98,1.52))
  ball('Mirror glass','Chrome',(2.71,sg*25.26,27.61),(.32,1.88,.96))
 box('Chassis','Black',(0,0,5.3),(114,33,3.2));box('Floor','Black',(0,0,5.7),(50,48,2.1))
 for o in (B,F):cyl('Axle','Gunmetal',(o,0,R),(0,1,0),.91,39)
 for x in [-57,-22,19,56]:
  cyl('Fastener','Gunmetal',(x,0,3.58),(0,0,1),1.65,.32)
  for a in [0,PI/2]:box('Screw','Black',(x,0,3.403),(2.1,.34,.05),[(cos(a),sin(a),0),(-sin(a),cos(a),0),(0,0,1)])
 cyl('Speaker','Black',(0,0,3.65),(0,0,1),11.8,1.1,64,.34)
 for x in [-7,-3.5,0,3.5,7]:
  for s in [-1,1]:box('Grille','Void',(x,s*4.2,3.05),(1,6-.32*abs(x),.18))
 box('Switch','Red',(32,-10,3.2),(3.2,2.5,1.55))
 cyl('QC','Green',(-30,8,3.63),(0,0,1),3.2,.19)
 for sg in [-1,1]:
  box('Intake rail','Black',(11,sg*20,5.35),(26,6.75,1.2))
  for x0,x1 in [(-64,-49.7),(-24.9,27.3),(53.1,65)]:
   patch('Underside','Lip',lin(x0,x1,52),lin(0,1,7),lambda x,v:surf(x,sg*2)*(1-v)+A([x,sg*14,5])*v)

# The cabin uses station lines, not primitives. The aft stations are continuous into the gate.
roof=CubicSpline([-59,-53,-45,-35,-24.5,-18,-10,-3,2,8,16,23,29],
                  [25.98,27.2,30.35,34.25,37.58,38.28,38.48,38.32,37.85,35.85,31.8,28,24.95])
def cabin(a,v,up=0):
 s=1 if v>0 else -1;v=abs(v)
 x=a+v**3*(3.0*math.exp(-((a+53)/16)**2)-5.8*math.exp(-((a-23)/18)**2))
 # Parametric transverse roof crown and flared sides, terminating exactly at the scuttle.
 w=beam(x)[0]*.837
 y=w*(v+.042*math.sin(v*PI))
 z0=skin(x,y/(beam(x)[0]*.877))[2]
 z=z0+max(0,roof(a)-z0)*(1-.088*v**2-.912*v**9)
 return A([x,s*y+up*s*v**6,z+up*(1-.75*v**9)])
def canopy():
 global link
 # parcel shelf, luggage bay, exposed moulding, top hinge
 box('Cargo tub','Black',(-44,0,16.8),(30,36,1.1))
 for s in [-1,1]:
  box('Cargo side','Black',(-43.8,s*17.42,20.56),(28,1.23,7.8))
  cyl('Hinge','Satin',(-24.3,s*10,34.72),(0,1,0),.8,8)
  tube('Hinge support','Black',[(-24.5,s*10,26),(-24.3,s*10,34.7)],.84)
 for x in [-58,-29.4]:box('Bulkhead','Black',(x,0,20.9),(1.22,35.9,7.78))
 box('Rear trim','Satin',(-37,0,23.8),(15,34,1.05))
 for y in range(-14,15,7):box('Trim inset','Black',(-37,y,24.4),(11.9,5.8,.22))
 cyl('Detail','Gunmetal',(-51,0,18.8),(0,0,1),5.7,2.6,42)
 for r in [2.2,3.4,4.8]:ring('Detail','Silver',(-51,0,20.15),(0,0,1),r,.13)
 for x in [-1,1]:box('Detail','Satin',(-51,x*10,18.8),(7,6,2.4))
 for post,lo,hi in [('Frame',-24.5,29),('Tailgate',-58.67,-24.86)]:
  link=post
  patch('Canopy','Sunburst',lin(lo,hi,74),lin(-1,1,77),cabin,True)
  for s in [-1,1]:
   tube('Window sill','Panel',[cabin(a,s*.991,.22) for a in lin(lo,hi,68)],.115)
  if post=='Frame':
   for s in [-1,1]:
    def surfside(x,t,d):
     # Rounded quarter window with concentrated edge loops
     v=.76+.23*t
     low=-22.55+6.4*(1-t)**2.65+2.2*t**14
     high=2.2+19.5*t**.8-2.3*t**15
     return cabin(low+(high-low)*x,v*s,d)
    patch('Window frame','Border',lin(0,1,72),lin(0,1,37),lambda x,t:surfside(x,t,.15),s==1)
    patch('Side glass','Glass',lin(.046,.975,70),lin(.076,.928,34),lambda x,t:surfside(x,t,.244),s==1)
    tube('Window post','Black',[surfside(.146,t,.27) for t in lin(.055,.974,45)],.26)
    tube('Rain rail','Border',[surfside(.028,t,.07) for t in lin(.14,.96,28)],.31)
   def windscreen(t,v,d):
    start=1.2+2.95*v*v+2.3*abs(v)**14
    end=28.9-2.65*v*v-3.55*abs(v)**14
    return cabin(start+(end-start)*t,v*(.745+.212*t),d)
   for col,l,r,w,d in [('Border',0,1,1,.13),('Glass',.052,.908,.968,.205)]:
    patch('Windscreen',col,lin(l,r,45),lin(-w,w,71),lambda x,v:windscreen(x,v,d),True)
   for j in [0,1]:
    tube('Wiper','Black',[windscreen(.92-.036*t,t*.92-.94+j*.95,.31) for t in lin(0,1,35)],.23)
    tube('Wiper arm','Satin',[windscreen(.966-.064*t,t*.38-.9+j*.95,.34) for t in lin(0,1,19)],.145)
  else:
   def back(t,v,h):
    a=-55.7+6*v*v+6*abs(v)**6
    b=-26.9-1.47*v*v-2.7*abs(v)**10
    return cabin(a+t*(b-a),v*(.85-.083*t),h)
   for col,l,r,w,d in [('Border',0,1,1,.14),('Glass',.052,.943,.948,.205)]:
    patch('Rear glass',col,lin(l,r,59),lin(-w,w,71),lambda x,v:back(x,v,d),True)
   for a in lin(.18,.87,7):
    tube('Heater','Satin',[back(a,v,.215) for v in lin(-.82,.82,48)],.021,5)
   tube('Hatch gap','Panel',[cabin(-24.89,v,.08) for v in lin(-1,1,69)],.15)
   tube('Hatch gap','Panel',[cabin(-58.65,v,.2) for v in lin(-1,1,69)],.135)
   patch('Inner lining','Black',lin(-58,-25,55),lin(-.9,.9,49),lambda a,b:cabin(a,b,-.65))
   for x in [-58.67,-24.86]:
    patch('Gate edge','Lip',lin(-1,1,68),[0,1],lambda v,t:cabin(x,v*.98,-t*.06))
   for s in [-1,1]:
    patch('Gate edge','Lip',lin(-58.67,-24.86,48),[0,1],lambda x,t:cabin(x,s*.979,-t*.05))
    extrude('Wing uprights','Sunburst',[(-62.2,s*19.55,32.99),(-57.25,s*19.55,25.7),(-47.9,s*19.55,26.4),(-58.5,s*19.55,32.9)],(0,s*1.6,0))
   def wing(y,t):
    k=y/21.48
    return A([-61.8+2.3*k*k-3.25*cos(t),y,32.5+.58*k*k+.53*sin(t)+.52*cos(t)])
   grid('Aerofoil','Sunburst',[[wing(y,t) for t in lin(0,2*PI,30,endpoint=False)] for y in lin(-21.48,21.48,55)],closed=True)
   for s in [-1,1]:
    p=[wing(21.48*s,t) for t in lin(0,2*PI,30,endpoint=False)]
    mesh('Wing end','Sunburst',p,[tuple(range(30))],False)
 link='Frame'
def lamps():
 global link
 for s,tag in [(-1,'R'),(1,'L')]:
  # Recess surrounds the pivoted cover
  def cover(x,v,d=0):
   return skin(x,v*s,d)
  patch('Lamp cavity','Void',lin(46.9,61.5,26),lin(.531,.99,14),lambda x,v:cover(x,v,-min(1.1+.45*(x-46.9),6.45)),s>0)
  for y in [.531,.99]:
   patch('Lamp cavity','Black',lin(46.9,61.5,24),[0,1],lambda x,a:cover(x,y,-min(1.1+.45*(x-46.9),6.45)*a))
  for x in [46.9,61.5]:
   patch('Lamp cavity','Black',lin(.531,.99,18),[0,1],lambda y,a:cover(x,y,-min(1.1+.45*(x-46.9),6.45)*a))
  link='Lamp_'+tag
  patch('Lid','Sunburst',lin(48.2,58.85,29),lin(.568,.927,22),lambda x,v:cover(x,v,.048),s>0)
  for y in [.568,.927]:
   patch('Cartridge','Black',lin(48.2,58.85,29),[0,1],lambda x,a:cover(x,y,-(.44+.305*(x-48))*a))
   tube('Lid seal','Panel',[cover(x,y,.015) for x in lin(48.1,58.88,40)],.14)
  for x in [48.2,58.85]:
   tube('Lid seal','Panel',[cover(x,y,.016) for y in lin(.566,.929,22)],.15)
  def lens(u,v,offset=.01):
   edge=cover(58.47,.75+u*.16,-.46)
   return edge+[offset+.35*(v-1),0,2.17*(v-1)]
  patch('Lamp front','Border',lin(-1,1,21),[-1,1],lens, s<0)
  for col,a,d in [('Chrome',.88,.12),('Lens',.75,.19)]:
   ellipse('Headlight',col,lambda u,v:lens(u,v,d),a,a,.46)
  for j in range(-5,6):
   tube('Prism','Silver',[lens(j*.128,v,.21) for v in [-.52,.52]],.055,5)
  link='Frame'


def wheels():
 global link
 for tag,o in parts.items():
  if not tag.startswith('Wheel'):continue
  link=tag;q=1 if o[1]>0 else -1;d=A([0,q,0])
  def w(r,t,y):return o+A([r*cos(t),q*y,r*sin(t)])
  def axle(m,r,h,y,e=.07):cyl('Hub',m,w(0,0,y),d,r,h,56,e)
  width=cfg['tire_width_mm']/2
  lathe('Tyre','Rubber',o,d,[(7.35,-width),(9.3,-width),(9.87,-3.92),(10.24,-3.52),(R-.12,-3.18),(R-.12,3.18),(10.24,3.52),(9.87,3.92),(9.35,width),(7.35,width),(7.35,-width)],96)
  for k in range(64):
   t=2*PI*k/64
   for j in range(4):
    y=(j-1.5)*1.58;t0=t+.036*(j%2)
    grid('Blocks','Tread',[[w(r,t0+u+.015*(1 if j<2 else -1)*v,y+v) for v in [-.69,.69]] for r,u in [(R-.15,-.043),(R,-.03),(R,.03),(R-.15,.043)]])
  for i in [7.8,8,9.45]:
   ring('Mould lines','Rubber',w(0,0,width),d,i,.074,72,5)
  lathe('Rim','Silver',o,d,[(6.55,-3.93),(7.44,-3.93),(7.54,3.95),(7.46,4.13),(7.18,4.21),(6.99,4.15),(6.77,3.8),(6.55,-3.93)],80)
  ring('Rim','Chrome',w(0,0,4.1),d,7.25,.18,76)
  axle('Satin',5.65,.55,1.65);axle('Gunmetal',4.98,.2,1.99)
  for i in range(18):cyl('Disc hole','Black',w(4.53,2*PI*i/18,2.1),d,.155,.05,9)
  box('Caliper','Red',w(4.81,PI,2.2),(1.84,.86,4.4))
  for i in range(5):
   t=PI*.5+2*PI*i/5
   def spoke(x,r,y):return w(0,t,y)+A([r*cos(t)-x*sin(t),0,r*sin(t)+x*cos(t)])
   rows=[]
   for r,a,y in [(1.35,1.45,3.48),(2.2,1.48,3.62),(3,1.23,3.73),(4.6,.84,3.89),(5.65,.92,3.98),(6.2,1.24,4),(6.98,1.7,4)]:
    rows.append([spoke(a*u,r,y+v) for u,v in [(-1,-.66),(-1,-.18),(-.85,0),(-.65,.07),(.65,.07),(.85,0),(1,-.18),(1,-.66)]])
   grid('Five spoke','Silver',rows,closed=True)
   tube('Spoke ridge','Chrome',[spoke(x,r,y) for x,r,y in [(0,3.2,3.82),(0,4.7,4),(0,6.5,4.08)]],.096,5)
   cyl('Lug','Gunmetal',w(1.84,t+.62,3.92),d,.34,.54,6)
  axle('Silver',2.4,1.64,3.04);axle('Gunmetal',1.21,.51,3.9);axle('Chrome',.94,.42,4.06)
 link='Frame'
glyphs={'8':['01110','10001','10001','01110','10001','10001','01110'],'0':['01110','10001','10001','10001','10001','10001','01110'],'R':['11110','10001','10001','11110','10100','10010','10001'],'E':['11111','10000','10000','11110','10000','10000','11111'],'D':['11110','10001','10001','10001','10001','10001','11110'],'S':['11111','10000','10000','11111','00001','00001','11111'],'U':['10001','10001','10001','10001','10001','10001','11111'],'N':['10001','11001','11001','10101','10011','10011','10001'],'1':['00100','01100','00100','00100','00100','00100','01110'],'3':['11110','00001','00001','01110','00001','00001','11110'],'7':['11111','00001','00010','00010','00100','00100','00100'],'-':['00000','00000','00000','11111','00000','00000','00000'],'X':['10001','10001','01010','00100','01010','10001','10001']}
def stamp(chars,project,cw,ch,col,label):
 for k,c in enumerate(chars):
  for j,row in enumerate(glyphs[c]):
   for i,on in enumerate(row):
    if on=='1':
     u=(k*6+i-(len(chars)*6-2)*.5);v=3-j
     mesh(label,col,[project((u+du)*cw,(v+dv)*ch) for du,dv in [(-.535,-.53),(.535,-.53),(.535,.53),(-.535,.53)]],[(0,1,2,3)],False)
def trim():
 # Coordinates sampled from the current front and rear profiles, including the curved returns.
 for sg in [-1,1]:
  stamp('REDSUNS',lambda x,z:side(-38.2-sg*(x+.09*z),23.55+z,sg,.079),.304,.368,'Red','Quarter graphic')
  for j,l in enumerate([6.6,4.45,5.52,4.16,6.85]):
   z=16.75-.67*j
   for i in range(8):
    if i==4 or (j==1 and i==2):continue
    tube('Sponsor script','Ink',[side(16.7-(i+k)*l/8,z,sg,.052) for k in [0,.86]],.136,5)
  for j in [0,1,2]:
   tube('Door motif','Red',[side(16.4+dx-j*.4,17.55+dz,sg,.06) for dx,dz in [(0,0),(-.54,1.1),(-1.43,1.53)]],.115,5)
 for sign in [1,-1]:
  def face(y,z,ext=.08):
   e=66.875*sign
   if abs(y)>beam(e)[0]*.877:
    lo=53;hi=66.875
    for k in range(15):
     a=(lo+hi)*.5
     if abs(side(sign*a,z,1)[1])>abs(y):lo=a
     else:hi=a
    if abs(y)>beam(e)[0]*.999:e=sign*lo
    else:
     # Transition between flat end face and quarter
     e=sign*(66.875-(66.875-lo)*max(0,(abs(y)/beam(e)[0]-.877)/.123))
   return [e+sign*ext,y,z]
  if sign==1:
   for col,h,y,z in [('Panel',2.81,14.92,7.89),('Void',2.48,14.45,7.92)]:
    ellipse('Mouth',col,lambda a,b:face(a*(1-.064*b),z+b,.14 if col=='Panel' else .24),y,h,.65)
   for z in [6.75,7.55,8.35]:tube('Slat','Satin',[face(y,z,.3) for y in lin(-12.5,12.5,34)],.115)
   for s in [-1,1]:
    for col,l,h,offset in [('Panel',4.39,1.81,.21),('Black',4.06,1.59,.37),('Gunmetal',3.52,1.02,.45)]:
     ellipse('Running lights',col,lambda a,b:face(s*(19.7+a),11.53+b+.17*a,offset),l,h,.85)
    tube('Front marker','Amber',[face(s*y,7.2+(y-20)*.14,.41) for y in lin(17.9,22.7,20)],.48)
   tube('Front lip','Lip',[face(y,5,.05) for y in lin(-19,19,54)],.39)
   tube('Nose badge','Silver',[skin(63.15+.69*cos(t),.046*sin(t),.137) for t in lin(0,2*PI,40)],.113)
   tube('Nose badge','Gunmetal',[skin(x,u,.145) for x,u in [(62.9,-.038),(63.5,0),(62.9,.038)]],.13)
  else:
   for col,w,z,h,ext in [('Black',24.25,19.7,3.08,.32),('Border',23.91,19.76,2.77,.46)]:
    ellipse('Tail lamp panel',col,lambda a,b:face(a,z+b,ext),w,h,.43,110)
   for s in [-1,1]:
    for y in (12,18):
     ellipse('Rear optics','Wine',lambda a,b:face(s*(a+y),19.78+b,.61),2.52,2.07)
     tube('Rear optics','Red',[face(s*(y+1.88*cos(t)),19.78+1.49*sin(t),.68) for t in lin(0,2*PI,42)],.128)
    tube('Reflector','Red',[face(s*y,8.35,.33) for y in lin(12.8,18.6,24)],.54)
   stamp('RX-7',lambda a,b:face(a,19.72+b,.56),.216,.22,'Chrome','Rear emblem')
   cyl('Exhaust','Silver',(-63.5,-15,7.03),(-1,0,0),1.73,6)
   cyl('Exhaust','Void',(-66.6,-15,7.03),(-1,0,0),1.35,.15)
  z=10.9 if sign>0 else 11.1
  box('Plate bracket','Border',(sign*67.17,0,z),(.72,12.48,6.35))
  box('Plate','White',(sign*67.56,0,z),(.12,11.25,5.37))
  stamp('RX-7',lambda a,b:face(sign*a,z+1.48+b,.796),.16,.16,'Ink','Plate lettering')
  stamp('8-301',lambda a,b:face(sign*a,z-.77+b,.796),.249,.374,'Ink','Plate lettering')
def build():
 geo.clear()
 body();canopy();lamps();wheels();trim()
 # Crown the bumper faces. The same continuous warp is applied to all trims.
 for (part,n,m,smooth),(vs,fs) in geo.items():
  if part!='Frame' or n in ['Chassis','Axle','Plate','Plate bracket','Plate lettering','Exhaust']:continue
  xyz=np.asarray(vs,dtype=float);x,y,z=xyz.T
  fall=np.clip((np.abs(x)-51.0)/15.875,0,1)
  x-=np.sign(x)*(fall**2)*(2.7*(y/24)**2+.0165*(z-13.0)**2)
  vs[:]=list(xyz)
 return geo
if __name__=='__main__':
 build()
 for g,(v,f) in geo.items(): assert np.isfinite(A(v)).all(),g
 print(len(geo),sum(len(v) for v,f in geo.values()),sum(len(f) for v,f in geo.values()))
