"""Landmark alignment to frozen geometry, followed by an independent external contour score."""
from media import *
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from shape import cabin,skin,F,B,R as radius,T
data=np.load(R/'geometry.npz');v=data['v'];tri=data['f']
# Order: front/rear hub, left mirror, wing left/right tip, lower A-pillar, windscreen top, gate split, filler cover
xyz=np.array([[F,T+4,radius],[B,T+4,radius],[4.6,24.85,27.56],[-59.5,21.45,33.1],[-59.5,-21.45,33.1],cabin(22.7,.921),cabin(4.3,.733),cabin(-24.5,.72),[-51.3,26.6,19.4]])
views={
 4:(0,[[419,393],[763,367],[584,311],[889,258],[838,151],[515,310],[592,248],[710,242],[830,320]],
 [[298,319],[301,285],[320,250],[333,225],[351,212],[372,203],[426,194],[514,189],[563,167],[591,161],[648,156],[695,159],[757,173],[783,174],[824,149],[851,149],[847,159],[876,189],[888,213],[893,251],[904,254],[879,279],[886,310],[880,331],[862,349],[833,362],[811,365],[804,377],[786,390],[765,395],[739,394],[723,388],[711,379],[592,383],[477,397],[460,411],[436,421],[413,427],[390,425],[362,412],[341,410],[320,398],[308,368]],[-.12,1,.89],(592,287),4.45),
 3:(182,[[296,198],[513,345],[390,191],[617,306],[752,195],[358,167],[419,148],[508,185],[561,330]],
 [[257,146],[262,130],[293,108],[328,86],[373,66],[406,52],[428,51],[457,59],[504,84],[536,83],[563,94],[612,127],[647,153],[704,184],[717,193],[744,186],[769,198],[748,222],[755,239],[752,245],[763,265],[749,297],[719,333],[676,362],[630,388],[609,390],[579,386],[557,376],[535,384],[513,378],[495,364],[479,331],[329,231],[311,234],[293,224],[279,203],[268,193]],[-.95,1,1.1],(488,214),3.94),
 2:(98,[[385,255],[619,292],[498,223],[714,228],[726,152],[452,215],[514,185],[582,186],[665,272]],
 [[326,225],[332,193],[346,163],[376,138],[391,131],[432,130],[482,139],[522,127],[557,127],[599,132],[660,155],[699,155],[713,149],[737,148],[734,155],[743,183],[740,212],[731,239],[727,262],[714,283],[686,297],[657,301],[642,311],[620,316],[595,311],[579,295],[490,280],[421,272],[409,277],[393,280],[375,277],[359,266],[351,253],[340,247]],[-.31,1,.85],(536,224),3.01)}
def proj(k):
 n,uv,outline,direction,uv0,px=views[k];im=frame(k,n);h,w=im.shape[:2]
 # Further image observations spanning the far half of the hood to avoid a near-side-only camera.
 extras={4:[[348,327],[355,218],[579,167]],2:[[366,197],[398,137],[528,131]],3:[[282,130],[428,60],[491,86]]}
 uv=uv+extras[k]
 points3=np.vstack([xyz,skin(53.5,.746),skin(53.5,-.746),cabin(4.3,-.733)])
 axis=-np.array(direction);axis/=np.linalg.norm(axis)
 ex=np.cross(axis,[0,0,1]);ex/=np.linalg.norm(ex);ey=np.cross(axis,ex)
 rv=Rotation.from_matrix(np.vstack([ex,ey,axis])).as_rotvec()
 p0=np.r_[rv,*uv0,np.log(px),np.log(w*1.03)]
 def cam(z,points):
  f=np.exp(z[6]);s=np.exp(z[5]);r=Rotation.from_rotvec(z[:3]).as_matrix()
  p=(points-[0,0,18])@r.T+np.r_[(z[3:5]-[w/2,h/2])/s,f/s]
  return f*p[:,:2]/p[:,2:]+[w/2,h/2]
 def res(z):return np.r_[((cam(z,points3)-uv)*np.array([1.6,1.6,1,1,1,1,1,.8,.85,1,1,1])[:,None]).ravel(),(z[6]-p0[6])*15]
 opt=least_squares(res,p0,loss='linear')
 z=opt.x;diff=cam(z,points3)-np.array(uv);pix=cam(z,v)
 seed=np.zeros((h,w),np.uint8);truth=seed.copy()
 cv.fillPoly(truth,[np.int32(outline)],255)
 coords=np.int32(np.round(pix*4))
 for t in coords[tri]:cv.fillConvexPoly(seed,t,255,shift=2)
 cs=cv.findContours(seed,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_NONE)[0]
 mask=np.zeros_like(seed);cv.drawContours(mask,cs,-1,255,-1)
 iou=np.count_nonzero(mask&truth)/np.count_nonzero(mask|truth)
 def boundary(u):return u-cv.erode(u,np.ones((3,3),np.uint8))
 def dist(m,t):return cv.distanceTransform(255-boundary(t),cv.DIST_L2,0)[boundary(m)>0]
 ds=np.r_[dist(mask,truth),dist(truth,mask)]
 record=dict(clip=k,frame=n,role='development' if k==4 else 'diagnostic',iou=iou,symmetric_edge_mean_px=np.mean(ds),symmetric_edge_p95_px=np.percentile(ds,95),camera_landmark_rmse_px=np.sqrt(np.mean(np.sum(diff**2,axis=1))),anchor_errors_px=np.round(diff,2),camera=z,reference=uv,manual_outline=outline)
 print(k,iou,np.mean(ds),np.percentile(ds,95),np.round(diff,1))
 dump(D/f'evaluation/projection_{k}.json',record)
 cv.polylines(im,[np.array(outline,np.int32)],True,(243,247,252),2,cv.LINE_AA)
 cv.drawContours(im,cs,-1,(83,240,39),2,cv.LINE_AA)
 x,y,ww,hh=cv.boundingRect(np.int32(outline))
 cv.imwrite(str(D/f'evaluation/overlay_{k}.png'),im[max(y-34,0):y+hh+34,x-36:x+ww+36])
for k in views:proj(k)
