"""Metric cuboid and per-face RGB from calibrated, rectified R views.
Corners are marked explicitly. Input pose is in the initial object frame, +Z up.
"""
from pathlib import Path
import json
import cv2
import numpy as np
from scipy.optimize import least_squares
import trimesh

# Coordinates of the labelled cuboid corners, with the bottom on the table.
UNIT=np.array([[-.5,-.5,0],[.5,-.5,0],[.5,.5,0],[-.5,.5,0],
               [-.5,-.5,1],[.5,-.5,1],[.5,.5,1],[-.5,.5,1]])
# Top left, top right, bottom right, bottom left when seen from outside.
FACES=dict(front=[4,5,1,0],right=[5,6,2,1],back=[6,7,3,2],left=[7,4,0,3],
           top=[7,6,5,4],bottom=[0,1,2,3])
NORMAL=dict(zip(FACES,[[0,-1,0],[1,0,0],[0,1,0],[-1,0,0],[0,0,1],[0,0,-1]]))
SIZE=(384,320)
RECT=np.float32([[0,0],[SIZE[0]-1,0],[SIZE[0]-1,SIZE[1]-1],[0,SIZE[1]-1]])

def project(P,points):
    uv=np.c_[points,np.ones(len(points))]@np.array(P).T
    if np.any(uv[:,2]<=0): raise ValueError("point behind camera")
    return (uv[:,:2]/uv[:,2:]).astype(float)

def visible(P,points):
    eye=-np.linalg.solve(np.array(P)[:,:3],np.array(P)[:,3])
    result={}
    for name,ids in FACES.items():
        ray=eye-points[ids].mean(0)
        cosine=ray@NORMAL[name]/np.linalg.norm(ray)
        if cosine>.001: result[name]=float(cosine)
    return result

def paint(P,dim,tex,shape=(600,800)):
    """Render planar faces by perspective projection, no access to any input view."""
    image=np.full((*shape,3),[67,57,51],np.uint8)
    mask=np.zeros(shape,np.uint8)
    pts=UNIT*dim
    pix=project(P,pts)
    for key in visible(P,pts):
        xy=pix[FACES[key]].astype(np.float32)
        M=cv2.getPerspectiveTransform(RECT,xy)
        tile=cv2.warpPerspective(tex[key],M,shape[::-1],borderMode=cv2.BORDER_REPLICATE)
        face=cv2.fillConvexPoly(np.zeros_like(mask),xy.round().astype(np.int32),255)
        cv2.copyTo(tile,face,image)
        mask|=face
    return image,mask

def scene_glb(dim,textures,dest):
    from PIL import Image
    scene=trimesh.Scene()
    for key,ids in FACES.items():
        uv=np.float32([[0,1],[1,1],[1,0],[0,0]])
        rgb=Image.fromarray(cv2.cvtColor(textures[key],cv2.COLOR_BGR2RGB))
        mat=trimesh.visual.material.PBRMaterial(name=key,baseColorTexture=rgb,metallicFactor=0.,roughnessFactor=.8)
        visual=trimesh.visual.TextureVisuals(uv=uv,material=mat)
        vertices=(UNIT[ids]-[0,0,.5])*dim
        g=trimesh.Trimesh(vertices=vertices,faces=[[0,2,1],[0,3,2]],visual=visual,process=False)
        scene.add_geometry(g,geom_name=key)
    scene.export(str(dest))

def reconstruct(src,dest,exclude=None):
    src,dest=Path(src),Path(dest)
    dest.mkdir(exist_ok=True,parents=True)
    views=[]
    for v in json.loads((src/"views.json").read_text()):
        if v["trial_id"] not in {f"R0{i}" for i in range(1,6)}: raise ValueError("non-R image")
        if v["trial_id"]==exclude: continue
        if v["phase"]!="pre_contact" or not v.get("metric"):
            raise ValueError("unobservable: metric pre-contact view required")
        img_path=(src/v["image"]).resolve()
        if not img_path.is_relative_to(src.resolve()): raise ValueError("invalid image path")
        im=cv2.imread(str(img_path))
        if im is None: raise ValueError("missing reference image")
        ids=np.array(v["ids"],int)
        P=np.array(v["P"],float)
        if len(ids)<4 or P.shape!=(3,4): raise ValueError("bad calibration")
        views.append((P,ids,np.array(v["xy"]),im,v["trial_id"]))
    if not views: raise ValueError("no visible evidence")
    def residual(d):
        return np.hstack([(project(P,UNIT[ids]*d)-xy).ravel()/np.sqrt(len(ids))
                          for P,ids,xy,_,_ in views])
    fit=least_squares(residual,[.075,.05,.05],bounds=(.005,.5),loss="soft_l1",f_scale=.5)
    if np.linalg.matrix_rank(fit.jac)<3 or not fit.success: raise ValueError("unobservable geometry")
    dim=fit.x
    candidates={k:[] for k in FACES}
    errors=[]
    for P,ids,xy,im,tag in views:
        pix=project(P,UNIT*dim)
        errors.extend(np.linalg.norm(pix[ids]-xy,axis=1))
        for key,weight in visible(P,UNIT*dim).items():
            corners=pix[FACES[key]].astype(np.float32)
            if weight<.15 or not set(FACES[key])<=set(ids): continue
            if np.any(corners<1) or np.any(corners>=np.array(im.shape[:2][::-1])-1): continue
            M=cv2.getPerspectiveTransform(corners,RECT)
            patch=cv2.warpPerspective(im,M,SIZE)
            candidates[key].append((patch,weight**2,tag))
    tex={}
    for key,parts in candidates.items():
        if parts:
            imgs,w,_=zip(*parts)
            tex[key]=np.round(np.average(imgs,weights=w,axis=0)).astype("uint8")
        else:
            tex[key]=np.full((*SIZE[::-1],3),165,np.uint8)
        cv2.imwrite(str(dest/(key+".png")),tex[key])
    scene_glb(dim,tex,dest/"appearance.glb")
    meta=dict(dim_m=dim.tolist(),reprojection_rmse_px=float(np.sqrt(np.mean(np.square(errors)))),
              contributing_R={k:[p[2] for p in parts] for k,parts in candidates.items()},
              unknown=[k for k,parts in candidates.items() if not parts],frame="object center, meters, +Z up")
    (dest/"appearance.json").write_text(json.dumps(meta,indent=2))
    return meta

def compare(ref,est):
    from skimage.metrics import structural_similarity
    P=json.loads((ref/"camera.json").read_text())
    original=cv2.imread(str(ref/"heldout.png"))
    mask=cv2.imread(str(ref/"mask.png"),0)>0
    meta=json.loads((est/"appearance.json").read_text())
    tex={k:cv2.imread(str(est/(k+".png"))) for k in FACES}
    pred,mp=paint(P,meta["dim_m"],tex)
    fg=mask|(mp>0)
    dist=np.mean(np.square((pred.astype(float)-original)[fg]))
    _,ss=structural_similarity(original,pred,data_range=255,channel_axis=2,full=True)
    return pred,dict(psnr_union_db=float(10*np.log10(255**2/max(dist,1.e-9))),ssim_union=float(ss[fg].mean()),
                     silhouette_iou=float((mask&(mp>0)).sum()/fg.sum()))
