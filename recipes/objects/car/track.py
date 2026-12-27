"""Clip 02. Ellipse-fit the rear rim and estimate independent tabletop motion."""
from media import *
cv.setNumThreads(2);cv.setRNGSeed(13)
start=98;last=136
a=np.array([[84,646,307],[92,644,297],[98,619,292],[100,609,289],[116,515,272],[130,385,256],[136,297,238]],float)
def rim(f,n):
 x0,y0=[int(np.interp(n,a[:,0],a[:,j])) for j in [1,2]]
 p=f[y0-34:y0+34,x0-44:x0+44].astype(float)
 y,x=np.indices(p.shape[:2]);b,g,r=cv.split(p)
 mask=(b>59)&(g>72)&(r-b<101)&(r>70)&(b>r*.45)&(((x-44)/43)**2+((y-34)/30)**2<1)
 cc,_=cv.findContours(np.uint8(mask),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_NONE)
 con=max(cc,key=cv.contourArea)
 hull=cv.convexHull(con);center,sz,ang=cv.fitEllipse(hull)
 return np.r_[np.array(center)+[x0-44,y0-34],sz,ang,len(hull)]
def trans(p,H):return cv.perspectiveTransform(np.float32(p).reshape(-1,1,2),H).reshape(-1,2)
def table(im):
 # Static wood grain. Exclude car, hands and shadows. Fit directly to the reference, seeded by frame-to-frame motion.
 grey=cv.cvtColor(im,cv.COLOR_BGR2GRAY);hp=grey.astype(float)-cv.GaussianBlur(grey,(0,0),4.8)
 return np.uint8(np.clip(127+hp*7,0,255))
def track():
 c=video(2);video_frames={}
 for i in range(last+1):
  ok,im=c.read()
  if i>=87:video_frames[i]=im
 c.release()
 yy,xx=np.indices((540,960))
 def mask(n):
  x,y=[np.interp(n,a[:,0],a[:,j]) for j in (1,2)]
  return ((yy<y-210)&(xx>360))|((yy>y+79)&(xx>368- min(255,max(0,(n-95)*13))))|((xx>x+190)&(yy>60))|((xx>185)&(yy>y+108)&(n>114))
 frames=[];ms=[];rows=[];allH=[]
 for n,im in video_frames.items():
  g=table(im);w=mask(n)
  pts=cv.goodFeaturesToTrack(g,1100,.003,9,mask=np.uint8(w),blockSize=7).reshape(-1,2)
  if n==87:H=np.eye(3);nvalid=len(pts);err=0;fit=np.eye(3);aff=H
  else:
   p=oldpts
   q,ok,_=cv.calcOpticalFlowPyrLK(old,g,p,None,winSize=(39,39),maxLevel=2)
   qb,bok,_=cv.calcOpticalFlowPyrLK(g,old,q,None,winSize=(39,39),maxLevel=2)
   iy,ix=np.clip(q[:,1],0,539).astype(int),np.clip(q[:,0],0,959).astype(int)
   good=(ok.ravel()==1)&(bok.ravel()==1)&w[iy,ix]&(np.linalg.norm(qb-p,axis=1)<1.2)
   fit,u=cv.findHomography(p[good],q[good],cv.RANSAC,1.75)
   small,uu=cv.estimateAffinePartial2D(p[good],q[good],method=cv.RANSAC,ransacReprojThreshold=1.7)
   H=fit@H;aff=np.vstack([small,[0,0,1]])@aff
   err=np.median(np.linalg.norm(trans(p[good],fit)-q[good],axis=1)[u.ravel()==1]);nvalid=int(u.sum())
  old=g;oldpts=pts
  obs=rim(im,n);allH.append([H,aff]);rows.append([n,*obs,nvalid,err])
 ref=start-87
 tr=np.array(rows)
 st=[]
 for i,which in enumerate(['projective','similarity']):
  hh=np.array([x[i]@np.linalg.inv(allH[ref][i]) for x in allH])
  st.append(np.vstack([trans([p],np.linalg.inv(h))[0] for h,p in zip(hh,tr[:,1:3])]))
  np.save(R/(which+'.npy'),hh)
 # Longitudinal image axis from visible hubs at frame 98. Only a local scale.
 axis=np.array([-234.,-37]);size=np.linalg.norm(axis);axis/=size
 rows=np.c_[tr,*st,*( (p-p[ref])@axis/size for p in st)]
 with (D/'evaluation/rim.csv').open('w',newline='') as f:
  cw=csv.writer(f);cw.writerow('frame x y minor major deg rim_hull_pts table_inliers med_err_px refx refy simx simy disp_wb alternative_wb'.split());cw.writerows(rows)
 np.set_printoptions(suppress=True,precision=3)
 print(rows[:,[0,1,2,3,4,7,8,9,13,14]])
 print('ticks',np.diff(rows[:,13])*30)
if __name__=='__main__':track()
