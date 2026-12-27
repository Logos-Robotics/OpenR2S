"""Independent development-view comparison. Freeze geometry, estimate camera only on sparse landmarks."""
from batch import *
import numpy as np,cv2 as cv
from scipy.optimize import least_squares
if num==2:
 clip=4;origin=[0,0,110];init=[203,166,1.57,0,27,-6,550]
 outline=[[154,15],[162,6],[181,2],[197,3],[210,8],[214,15],[217,43],[215,54],[242,84],[249,104],[257,258],[254,288],[248,305],[233,315],[214,317],[192,311],[184,300],[174,266],[142,135],[142,104],[150,80],[164,56],[157,50]]
 a=[[0,0,223,184,14],[0,0,4,217,298],[-16.5,0,218,154,21],[16.5,0,218,215,21],[-32.7,0,147,143,142],[32.7,0,147,251,137],[0,-33,162,198,155],[0,-33,107,206,216],[0,16,223,181,2],[0,-16,223,185,26]]
elif num==3:
 clip=8;origin=[0,0,30];init=[258,145,1.48,55,47,0,600]
 outline=[[146,108],[160,100],[209,79],[224,52],[231,0],[309,0],[390,59],[347,127],[378,153],[369,211],[250,289],[163,184]]
 a=[[-67.5,-49,60,146,108],[67.5,-49,60,250,232],[67.5,49,60,378,153],[67.5,49,0,369,211],[67.5,-49,0,250,289],[-67.5,-49,0,163,184],[59,0,57,305,174],[-59,0,57,209,79]]
else:
 clip=8;origin=[0,0,77];init=[187,277,.80,180,-20,94,1100]
 outline=[[96,70],[103,64],[136,65],[214,83],[220,92],[216,101],[196,117],[220,164],[221,205],[240,248],[259,254],[264,287],[255,316],[257,348],[248,406],[234,460],[222,478],[199,489],[170,483],[147,470],[130,436],[119,389],[123,353],[115,327],[124,309],[135,281],[141,222],[150,160],[144,112],[117,98],[97,82]]
 a=[[-275,0,88,198,488],[-205,62,87,206,458],[204,0,74,169,103],[247,0,7,99,70],[266,0,162,219,88],[-105,74,61,192,380],[126,0,72,184,168]]
a=np.array(a);obs=a[:,3:]
def project(p,v):
 x,y,z=(np.asarray(p)-origin).T
 u,vv,scale,yaw,pitch,roll,d=v
 th,ph,r=np.deg2rad([yaw,pitch,roll])
 X=x*np.cos(th)+y*np.sin(th);h=-x*np.sin(th)+y*np.cos(th)
 Y=-h*np.sin(ph)-z*np.cos(ph);k=scale*d/(d+h*np.cos(ph)-z*np.sin(ph))
 return np.stack([u+k*(X*np.cos(r)-Y*np.sin(r)),vv+k*(X*np.sin(r)+Y*np.cos(r))],-1)
def error(v):return (project(a[:,:3],v)-obs).ravel()
diff=np.array([50,50,.4,1 if num==2 else 22,31,15,320])
v=least_squares(error,init,bounds=(init-diff,init+diff)).x
pic=get(clip,0);scale=640/max(pic.shape);pic=cv.resize(pic,None,fx=scale,fy=scale)
mask=np.zeros(pic.shape[:2],np.uint8);model=mask.copy();cv.fillPoly(mask,[np.int32(outline)],1)
with np.load(R/'points.npz') as pts:
 for name in pts:
  p=project(pts[name],v)
  for x,y in np.unique(np.round(p).astype(int),axis=0):
   if 0<=y<len(mask) and 0<=x<mask.shape[1]:model[y,x]=1
model=cv.morphologyEx(model,cv.MORPH_CLOSE,cv.getStructuringElement(cv.MORPH_ELLIPSE,(9,9)))
cont=cv.findContours(model,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0];cv.drawContours(model,cont,-1,1,-1)
cv.polylines(pic,[np.int32(outline)],True,(255,255,255),2,cv.LINE_AA)
cv.drawContours(pic,cont,-1,(61,235,90),1,cv.LINE_AA)
def edge(m):return m-cv.erode(m,np.ones((3,3),np.uint8))
def dist(m,t):return cv.distanceTransform(1-edge(m),cv.DIST_L2,5)[edge(t)>0]
d=np.r_[dist(mask,model),dist(model,mask)]
metrics=dict(clip=clip,frame=0,role='development',px='working image, long side 640',scale=scale,camera=v,anchors=a,outline=outline,landmark_rmse=np.mean(np.sum(error(v).reshape(-1,2)**2,1))**.5,visible_iou=np.sum(mask&model)/np.sum(mask|model),mean_edge=d.mean(),p95_edge=np.percentile(d,95),note='White manual visible outline, green projected GLB point cloud with 9px closing. Image clipped, soft object postures differ. Camera fitted, not calibrated.')
print(num,metrics['visible_iou'],metrics['mean_edge'],metrics['landmark_rmse'],v);dump(E/'projection.json',metrics)
cv.imwrite(str(E/'overlay.png'),pic)
