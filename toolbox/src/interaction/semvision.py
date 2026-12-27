"""Local CPU zero-shot classification. No frames, paths or free-form prompts in network requests."""
from pathlib import Path
import cv2
import numpy as np
from r2s_core.contracts import read,need,digest,fields,IDENTIFIER

CLIP_FILES={
    "tokenizer.json":"f7f3b7af117d467b58374797691a6438d3e6b9e9cef800dfd5dced7f697a90cd",
    "preprocessor_config.json":"6f638fb9401a6d6296feff533ee7efe657b787c49f954f82f5906b36ef2a1b1f",
    "text_model_quantized.onnx":"73baab855d406190da9faa498cfedf65f15cf309f4cc7385b7b032e6d08e5c3a",
    "vision_model_quantized.onnx":"583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299"}
REV="6b7c523703ae26e39be4b03774966f8571c7f523"
PROMPTS={
    "pill_bottle":["a plastic medicine bottle with a white screw cap and label","a pill bottle of vitamins"],
    "liquid":["a water bottle containing liquid","a bottle of soda or juice"],
    "tissue":["a soft rectangular pack of facial tissues wrapped in plastic","a package of boxed kleenex tissues"],
    "box":["a rigid cardboard shipping box","a wooden block"],
    "bag":["a plastic bag of food or snacks","a flexible pouch"],
    "cloth":["a soft cloth or towel","a folded piece of fabric"],
    "plush":["a fluffy stuffed animal plush toy","a small plush toy keychain"],
    "unknown":["a laptop and keyboard on a desk","an empty table or a hand"]}


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)


def vote(scores):
    # One vote per distinct clip. Score is a similarity, not a calibrated probability.
    x=np.asarray(scores,float)
    need(x.ndim==2 and x.shape[1]==len(PROMPTS) and len(x)>0 and np.isfinite(x).all(),"bad similarities")
    z=np.median(x,axis=0)
    a,b=np.argsort(-z)[:2]
    support=float((x.argmax(1)==a).mean())
    confident=support>=.6 and z[a]>=.20 and z[a]-z[b]>=.01
    return dict(label=list(PROMPTS)[a] if confident else "unknown",support=support,
                margin=float(z[a]-z[b]),scores=dict(zip(PROMPTS,z.tolist())))


def inputs(cfg,folder):
    train=cfg["train"]
    need(isinstance(train,list) and train and len(set(train))==len(train) and set(train)==set(cfg["videos"])
         and not set(train).intersection(cfg["holdout"]),"only modeling clips allowed")
    seen=set()
    result={}
    images=[]
    for key in train:
        need(IDENTIFIER.fullmatch(key) and not key.startswith("V0"),"training split")
        rec=cfg["videos"][key]
        fields(rec,["file"],["roi","sha256"])
        path=(folder/rec["file"]).resolve()
        fingerprint=digest(path)
        need(fingerprint not in seen and fingerprint==rec.get("sha256",fingerprint),"duplicate or changed video")
        seen.add(fingerprint)
        cap=cv2.VideoCapture(str(path))
        try:
            need(cap.isOpened(),"missing video")
            roi=rec.get("roi")
            frames=[]
            for i in range(7):
                ok,im=cap.read()
                if not ok:break
                if i not in (0,3,6):continue
                h,w=im.shape[:2]
                if roi is None:
                    side=round(min(w,h)*.60)
                    roi=[(w-side)//2,(h-side)//2,side,side]
                x,y,u,v=roi
                need(all(type(q)==int for q in roi) and min(x,y)>=0 and min(u,v)>=32 and x+u<=w and y+v<=h,"invalid ROI")
                # Preserve aspect ratio, pad the shorter side.
                crop=im[y:y+v,x:x+u,::-1]
                size=max(u,v)
                patch=np.full((size,size,3),127,np.uint8)
                left,top=(size-u)//2,(size-v)//2
                patch[top:top+v,left:left+u]=crop
                images.append(cv2.resize(patch,(224,224),interpolation=cv2.INTER_CUBIC))
                frames.append(i)
            need(frames and digest(path)==fingerprint,"no decodable initial frames or video changed")
            result[key]=dict(hash=fingerprint,roi=roi,frames=frames)
        finally:cap.release()
    return result,np.asarray(images)


def recognize(cfg,folder):
    from tokenizers import Tokenizer
    import onnxruntime as ort
    base=folder/cfg["weights"]
    for f,h in CLIP_FILES.items():need(digest(base/f)==h,"CLIP files changed")
    clips,images=inputs(cfg,folder)
    params=read(base/"preprocessor_config.json")
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=3
    def session(k):
        return ort.InferenceSession(str(base/(k+"_model_quantized.onnx")),opt,providers=["CPUExecutionProvider"])
    tok=Tokenizer.from_file(str(base/"tokenizer.json"))
    tok.enable_padding(pad_id=49407,pad_token="<|endoftext|>")
    ids=tok.encode_batch(["a photo of "+text for pair in PROMPTS.values() for text in pair])
    t=session("text").run(None,{"input_ids":np.array([item.ids for item in ids],np.int64)})[0]
    vectors=unit(unit(t).reshape(len(PROMPTS),2,-1).mean(axis=1))
    rgb=(images/255.-params["image_mean"])/params["image_std"]
    vision=session("vision")
    sim=np.vstack([unit(vision.run(None,{"pixel_values":np.ascontiguousarray(im.transpose(0,3,1,2),dtype=np.float32)})[0])@vectors.T
                   for im in np.array_split(rgb,(len(rgb)+3)//4)])
    scores=[]
    i=0
    for rec in clips.values():
        n=len(rec["frames"])
        v=np.median(sim[i:i+n],axis=0)
        rec["scores"]=dict(zip(PROMPTS,v.tolist()))
        rec["top"]=list(PROMPTS)[np.argmax(v)]
        scores.append(v)
        i+=n
    return dict(vote(scores),clips=clips,model="Xenova/clip-vit-base-patch32",revision=REV)
