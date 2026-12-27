"""Parametric soft pack. Millimetres in design coordinates, SI in scene."""
front=mat('Printed film','0C568D',.29,coat=.31,tex='wrap.png',bump=1350)
top=mat('Top film','2288B4',.26,coat=.34,tex='top.png',bump=1600)
film=mat('Heat seal','156197',.32,coat=.2)
end=mat('Wrapped folds','F2F0EB',.39,coat=.36,bump=1100)
paper=mat('Pulp','E8E5DF',.88,bump=3700)
lip=mat('Torn edge','93C4D7',.42)
shadow=mat('Dispensing throat','12233B',.86)
# Extrusion, rounded rectangle corners. Flat sides have small high-frequency folds concentrated around the seals.
def shell(x,y,z):
 r=np.maximum(abs(y)-42,0);s=np.maximum(abs(z-30)-23,0)
 a=7/np.maximum(np.hypot(r,s),7)
 y=y-np.sign(y)*r*(1-a);z=z-np.sign(z-30)*s*(1-a)
 u=x/67.5;v=y/49;h=(z-30)/30
 noise=np.sin(x*.13+v*4+h)+.58*np.sin(x*.29-5*v+3*h)+.28*np.sin(x*.51+h*4-v*4)
 folds=(.46*np.sin(v*14+7*u+11*h)+.24*np.cos(29*v-27*u+17*h)+.16*np.sin(87*u+16*v+28*h))*u**6
 x=x+u**9*(.5*np.cos(h*4-v*3)+folds)
 y+=v*(noise*.56+folds-1.7*u**8)
 z=z+np.maximum(h,0)**3*(noise*.7+folds-1.8*u**6-3.5*np.exp(-((x/39)**2+(y/18)**2)))+np.maximum(-h,0)**3*(.15+.13*np.sin(x*.2+y*.12))
 return np.stack([x,y,z],-1)
for sign in [-1,1]:
 x,z=np.meshgrid(lin(-67.5,67.5,175),lin(0,60,97));y=np.full_like(x,49*sign)
 patch('Film • face',front,shell(x,y,z),sign==1,np.stack([.5-sign*x/135,z/60],-1))
 v,u=np.mgrid[0:1:64j,-1:1:175j];x=u*67.5
 gap=5.1*np.sqrt(np.maximum(0,1-(u/.91)**8))
 y=sign*(gap+(49-gap)*v)
 patch('Film • shoulder',top,shell(x,y,np.full_like(x,60)),sign<0,np.stack([u*.5+.5,.5+y/98],-1))
 tube('Frayed lip',lip,shell(x[0],y[0],np.full(175,60)),.29)
 y,z=np.meshgrid(lin(-49,49,112),lin(0,60,230));x=sign*67.5+np.zeros_like(z)
 xyz=shell(x,y,z)
 t=(1-(y/49)**8)*(1-((z-30)/30)**8)
 xyz[:,:,0]+=sign*t*(.14*np.cos(z*4.27)+.6*np.cos(y*.44)+.18*np.cos(z*1.1+y*.54)+.35*np.cos(z*.45))
 patch('Folded stack',end,xyz,sign<0)
 for s in [-1,1]:
  for k in [-1,1]:
   v=lin(0,1,32)
   a=shell(np.full_like(v,67.5*sign),k*(46-v*26),30+s*(26-v*26));a[:,0]+=sign*.36
   tube('Diagonal seal',end,a,.34)
 y=lin(-48,48,99)
 for z in [29.6,30.1,30.6]:
  a=shell(np.full_like(y,67.5*sign),y,np.full_like(y,z));a[:,0]+=sign*.68
  tube('Heat seal',end,a,.24)
x,y=np.meshgrid(lin(-67.5,67.5,175),lin(-49,49,112))
patch('Base',film,shell(x,y,0*x),True)
ball('Opening',shadow,[0,0,54],[62.4,6,1.7])
# Free sheet with crimped outer bands, fine quilt pattern and registered creases.
u,t=np.meshgrid(lin(-1,1,431),lin(0,1,289))
x=u*(58.2+7.5*np.sin(t*1.45))-6*t+.8*np.sin(10*t+u*6)
z=53+88*t+t*(3.1*np.cos(4*u+.3)+1.6*np.cos(u*8))+.17*np.sin(4*x)*t**20
wave=4.2*np.sin(u*6+t*2)+2.32*np.sin(11*u+7*t)+.8*np.sin(22*u-15*t)
fold=5*np.exp(-((t-.43+.02*u)*45)**2)+2.4*np.exp(-((t-.95-.037*u)*80)**2)
fold+=10*np.exp(-((t-.36-.63*u)*12)**2-((u-.1)*3)**2)-8*np.exp(-((t-.41+.55*u)*13)**2-((u+.38)*4)**2)
fold+=np.exp(-4*t)*(8*np.sin(u*18+6*t)+6*np.sin(u*26-16*t))
y=2*t+.72*(wave-fold)*np.tanh(6*t)
dots=(((x+z+1)%3-1.5)**2+((z-x)%3-1.5)**2)
mask=(abs(u)>.89)|((abs(u)>.72)&(np.cos(x*.57)*np.cos(z*.55)>.10))
y-=.51*np.exp(-dots*2.8)*mask
for a in [-22,15,49]:
 for b in [76,113,142]:
  for r in np.linspace(0,2*pi,16,endpoint=False):
   y-= .43*np.exp(-((x-a-4.6*cos(r))**2+(z-b-4.6*sin(r))**2)*2.6)
  for j in range(1,10):
   y-= .43*np.exp(-((x-a)**2+(z-b+5+j*1.5)**2)*2.4)
   for k in [-1,1]:
    y-= .38*np.exp(-((x-a-k*6*sin(pi*j/10))**2+(z-b+4+j*1.25)**2)*2.3)
p=patch('Loose leaf',paper,np.stack([x,y,z],-1))
# glTF default double-sided. Fine rolled edge in lieu of duplicating the sheet.
tube('Loose hem',paper,np.stack([x[-1],y[-1],z[-1]],-1),.17)
look=studio([0,0,68],225,[.57,-1,.56],1.09,'748795')
render('front',quick)
if not quick:
 save('Tissue');save_glb('Tissue')
 for name,view in [('side',[1,-.001,.01]),('top',[0,-.001,1]),('face',[0,-1,.01])]:
  look(view,[0,0,69]);render(name)
def press(o,a,q):
 x,y,z=a.T;depression=q*11*np.exp(-((x-4)/33)**2-((y+15)/22)**2)*np.minimum(1,z/56)**3
 if o.name.startswith('Loose'):
  # rotate sheet backwards with a smooth anchored root
  L=np.maximum(0,z-55).copy();angle=q*(.51+.12*np.cos(x/47))
  a[:,1]+=L*np.sin(angle);a[:,2]-=L*(1-np.cos(angle))
 a[:,2]-=depression
 return a
exec((HERE/'morph.py').read_text(encoding='utf8'))
bake_mode(press,[-.09,.5,1.],[0,0,68],235,[1,-.62,.73])
