# Sealed transparent bottle. Vessel profile and solver share the same internal floor and cap.
liquid=read(E/'best_params.json');prof=np.array(read(S/'flip/case.json')['vessel']['profile_mm'])
def rr(z):return np.interp(z,prof[:,0]+5,prof[:,1])
pet=mat('PET','F4FBFF',.076,trans=.985,ior=1.565,coat=.12)
fluid=mat('Water','DCF3FF',.041,trans=.978,ior=1.333)
poly=mat('White HDPE','FAFBF7',.36,bump=2900)
band=mat('Sleeve','FAF9F6',.32,coat=.23,tex='sleeve.png')
cap=add('Closure',parent=main);cap.empty_display_size=.014;cap.location.z=.207
# Rounded foot lobes, concave gate recess and wall. Lower shell relief uses oblique scallops.
a=lin(-pi,pi,193)
def ring(r,z,k=0):
 r=r+0*a;z=z+0*a
 return np.stack((r*np.sin(a),-r*np.cos(a),z),-1)
rows=[ring(.03,6.1),ring(8,5.1),ring(13,3.6),ring(19,1.25+1.1*np.cos(5*a)),ring(24,1.29+1.25*np.cos(5*a)),ring(27,2.06+np.cos(5*a)),ring(29,3.9+.57*np.cos(5*a))]
for z in lin(5,181,270):
 r=rr(z)+.61 if z>12 else np.interp(z,[5,8,12],[29.8,30.7,31.51])
 wave=sum(np.exp(-((z-c-2.6*np.sin(3*a+.047*c))/1.42)**2) for c in [24,40,56,72,88,102])
 rows.append(ring(r-.82*wave,z))
rows.extend(ring(rr(z)+.63,z) for z in lin(182,210,32))
rows.extend(ring(r,z) for r,z in [(14.1,211),(14.1,218),(13.1,218)])
rows.extend(ring(rr(z)-(.97 if 20<z<107 else 0),z) for z in lin(217.95,13,172))
rows.extend([ring(28.8,8),ring(23,5.35),ring(15,6),ring(7,7),ring(.03,7.4)])
shell=patch('Clear body and five-foot base',pet,rows)
revolve('Neck support',pet,[(13.4,200),(16,200.5),(17,201.1),(17,202),(16,202.58),(13.5,202.7)])
revolve('Tamper band',poly,[(13.75,202.9),(16.3,203),(16.55,203.5),(16.55,206.2),(16.14,206.55),(13.8,206.55)])
revolve('Cap',poly,[(14.5,0),(16.1,0),(16.54,.46),(16.61,13.7),(16.36,14.69),(15.4,15.6),(13.9,15.97),(.001,16),(.001,14.74),(14.55,14.6),(14.5,0)],cap)
for j in range(104):
 t=j*2*pi/104
 tube('Knurl',poly,[(16.56*cos(t),16.56*sin(t),z) for z in [.83,13.73]],.21,6,cap)
for r,z in [(16.2,1),(16.14,13.96),(12.98,15.94)]:tube('Cap rim',poly,[(r*cos(t),r*sin(t),z) for t in a],.109,6,cap)
t=lin(0,4.6*pi,270);tube('External thread',pet,[(14.06*cos(v),14.06*sin(v),207.5+v*.64) for v in t],.42)
label=revolve('Bilingual wrap',band,[(32.94,107.2),(33,107.55),(33,161.9),(32.95,162.17)],N=192,uv=np.stack(np.meshgrid(lin(0,1,193),[0,.008,.992,1]),-1))
# Front artwork centred at azimuth -90. In this mesh the zero angle looks toward -Y.
label.rotation_euler[2]=pi/2
water=add('Contents',parent=main);water.empty_display_size=.01
z=liquid['level_mm'];ww=[(.02,8),(15,6.5),(23,5.8),(28,8.5)]
ww.extend((rr(x)-1.18,x) for x in lin(11,z,118));ww.extend([(rr(z)-1.27,z+.22),(rr(z)-1.83,z+.16),(.02,z+.1)])
watermesh=revolve('Static free surface',fluid,ww,water)
rng=np.random.default_rng(20)
for i in range(55):
 t=rng.uniform(-pi,pi);h=rng.uniform(163,192);r=rr(h)-.23;k=rng.uniform(.26,1.16)
 ball('Droplet',fluid,(r*cos(t),r*sin(t),h),(k,k,k*1.22),12,7)
look=studio([0,0,111],275,(.27,-1,.236),.774,'B5C6D1')
if not quick:save_glb('Wahaha');save('Wahaha')
render('front',quick)
label.rotation_euler[2]=-pi/2
render('reverse',quick)
label.hide_render=True;watermesh.data.materials[0]=mat('Water contrast','2193E5',.14,trans=.46,ior=1.333)
render('water',quick)
if not quick:save_glb('Interior')
