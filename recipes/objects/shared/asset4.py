"""Soft shark sewn panels in material coordinates, with a ventral recovery mode."""
blue=mat('Ocean • velour','405F6B',.92,fuzz=True)
white=mat('Ivory • velour','F1E9D7',.92,fuzz=True)
blue.node_tree.nodes['Principled BSDF'].inputs['Sheen Weight'].default_value=.33
seam=mat('Piping','365665',.91,fuzz=True)
gill=mat('Embroidery','2C4351',.87)
pink=mat('Rose lining','F2BBAA',.83,fuzz=True)
teeth=mat('Felt','FFF5DF',.84,fuzz=True)
eye=mat('Espresso','190F0D',.32,coat=.24)
ring=mat('Satin thread','613E2C',.58)
dot=mat('Catchlight','FAF7EC',.27)
spec=np.array([[-275,.2,.3,88],[-272,15,13,87],[-264,31,25,86],[-248,45,39,85],[-217,59,53,81],[-178,71,65,77],[-126,79,74,75],[-77,81,75,75],[-14,74,67,71],[35,62,54,69],[82,48,42,68],[125,37,34,69],[163,28,29,73],[189,21,24,75],[214,10,13,76],[221,.3,.3,76]])
body=PchipInterpolator(spec[:,0],spec[:,1:])
def outline(x):return .105+.18*np.exp(-((x+128)/142)**2)+1.44/(1+np.exp(-(x-74)/12))
def surf(x,a,off=0):
 x,a=np.broadcast_arrays(x,a)
 ry,rz,zc=np.moveaxis(body(x),-1,0)
 rip=(.51*np.sin(x*.074+3*a)+.52*np.sin(x*.13-5*a)+.26*np.sin(x*.19+9*a))*np.minimum(1,ry/15)
 rip+=np.exp(-((x-130)/60)**2)*(.44*np.sin(x*.4+2*a)+.33*np.cos(x*.33+6*a))
 rip+=off-1.2*np.exp(-(np.cos(a)*16)**2)*(np.sin(a)>.1)
 y=-(ry+rip)*np.cos(a)
 z=zc+(rz+rip)*np.sin(a)
 return np.stack([x,y,np.maximum(.05,z)],-1)
x=np.r_[lin(-275,-265,20,endpoint=False),lin(-265,220,271),221]
for j,m in enumerate([blue,white]):
 xx,t=np.meshgrid(x,lin(0,1,[107,63][j]));b=outline(xx)
 a=-b+(pi+2*b)*t if not j else pi+b+(pi-2*b)*t
 patch(['Dorsal panel','Belly panel'][j],m,surf(xx,a),uv=True)
for s in [-1,1]:
 a=-outline(x);a=pi-a if s==1 else a
 tube('Belly piping',seam,surf(x,a,.03),.69,6)
 # Gills and sewn eyes follow curved section
 for j in range(4):
  t=lin(-.19,.138,32);xx=-168+j*10.7-4*np.cos(t*15)+2*t
  tube('Gill',gill,surf(xx,t if s<0 else pi-t,.72),.88,9)
 def disk(name,m,r,h,base):
  t,u=np.meshgrid(lin(0,2*pi,81),lin(.0001,1,23))
  xx=-205+10.9*r*u*np.cos(t);a=.113+.164*r*u*np.sin(t)
  patch(name,m,surf(xx,a if s<0 else pi-a,base+h*np.sqrt(1-u*u)),s>0)
 disk('Iris',ring,1.07,1.54,.15);disk('Pupil',eye,.86,1.72,1.21)
 ball('Eye • glint',dot,surf(-208,.183 if s<0 else pi-.183,2.77),(1.95,1.17,1.77),23,12)
tube('Centre seam',seam,surf(x,pi/2,.15),.80)
# Smile inset, each notch follows belly curvature.
def mouth(t,v,h):
 t,v=np.broadcast_arrays(t,v);a=1.5*pi+t*1.04
 c=-231+25*t*t;span=17*(1-t**2)**.68
 return surf(c+v*span,a,h)
u,v=np.meshgrid(lin(-.999,.999,140),lin(-1,1,28))
patch('Smile',pink,mouth(u,v,1.34),True)
for s in [-1,1]:
 t=lin(-.999,.999,169);tube('Lip',white,mouth(t,s,1.7),1.24)
 for j in range(11):
  u,v=np.meshgrid(lin(-1,1,19),lin(0,1,9))
  f=.083*u+(j-5)*.169
  vv=s*(1.04-.52*v*(1-abs(u)**1.65)**.85)
  patch('Tooth',teeth,mouth(f,vv,2.7+.56*np.sin(v*pi)),s<0)
# Lobes lofted through asymmetric fabric cross sections. Each row is centre, half chord, loft.
def lobe(name,profile,axis,thick):
 c=PchipInterpolator(lin(0,1,len(profile)),profile)(lin(0,1,69))
 a=lin(0,2*pi,73);u=np.cos(a)[None,:,None];v=np.sin(a)[None,:,None]
 A=np.asarray(axis);B=np.asarray(thick)
 p=c[:,None,:3]+A*c[:,None,3:4]*u+B*c[:,None,4:5]*v
 p+=B*.47*np.cos(7*u+lin(0,17,len(c))[:,None,None])*(1-u*u)
 flip=np.cross(A,B)@(c[-1,:3]-c[0,:3])<0
 patch(name,blue,p,flip,True)
 for edge in [0,36]:tube('Fin seam',seam,p[:,edge],.72,6)
for side in [-1,1]:
 lobe('Pectoral fin',[[-99,side*52,63,41,16],[-100,side*73,61,46,22],[-97,side*94,54,43,21],[-87,side*121,43,35,17],[-63,side*145,32,24,12],[-42,side*158,27,11,7],[-34,side*161,26,.05,.08]],[1,0,0],[0,0,1])
lobe('Dorsal fin',[[-1,0,113,54,25],[0,0,132,56,24],[9,1,155,45,21],[25,3,183,33,15],[51,5,207,20,10],[66,6,216,9,6],[71,6,218,.09,.06]],[1,0,0],[0,1,0])
lobe('Caudal fin',[[247,0,7,.1,.1],[243,0,10,12,6],[228,0,23,22,12],[210,0,51,27,16],[204,0,74,25,19],[213,0,105,31,17],[231,0,131,29,14],[250,0,151,22,11],[264,0,164,11,6],[270,0,167,.08,.1]],[1,0,0],[0,1,0])
exec((HERE/'velour.py').read_text(encoding='utf8'))
look=studio([-12,0,87],623,[-.84,-1,.24],1.55,'AC9E93')
if not globals().get('scene_only'):render('front',quick)
if not quick and not globals().get('scene_only'):
 save('Shark');save_glb('Shark')
 for name,view in [('side',[0,-1,0]),('top',[0,-.001,1]),('face',[-1,-.38,.1])]:
  look(view,[0,0,94]);render(name)
# Visualise the belly-up initial condition above the support; the root and dorsal fin are not part of the mode.
main.rotation_euler[0]=pi;main.location.z=.220
if not globals().get('scene_only'):look([-.86,-1,1.13],[-9,0,130]);render('belly',quick)
def bend(o,a,q):
 x,y,z=a.T.copy();start=30.;length=167.
 distance=np.maximum(x-start,0)
 if 'Dorsal fin' in o.name or ('Fin seam' in o.name and z.max()>195):distance*=np.maximum(0,1-(z-124)/26)
 l=np.minimum(distance,length);tip=distance-l
 ang=2.82743338823*q;theta=l*ang/length
 X=l*np.sinc(theta/pi)+tip*np.cos(theta)
 Z=-l*np.sinc(theta/(2*pi))**2*theta*.5-tip*np.sin(theta)
 # The fin rolls towards horizontal as the tail folds ventrally.
 roll=(q*1.52)*np.clip(distance/186.,0,1)**2
 dy=y*np.cos(roll)-(z-73)*np.sin(roll)
 dz=y*np.sin(roll)+(z-73)*np.cos(roll)
 a[:,0]=x-distance+X+dz*np.sin(theta);a[:,1]=dy
 a[:,2]=73+Z+dz*np.cos(theta)
 return a
if not globals().get('scene_only'):
 exec((HERE/'morph.py').read_text(encoding='utf8'))
 bake_mode(bend,[-.10,.125,.25,.375,.50,.625,.75,.875,1.],[0,0,178],654,[-.29,-1,.66])
