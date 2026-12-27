"""Diagnostic side by side; never use measured target frames to drive the model."""
from batch import *
import cv2 as cv,numpy as np
from PIL import Image,ImageDraw,ImageFont,ImageOps
from functools import lru_cache
@lru_cache(None)
def font(n,b=False):return ImageFont.truetype(__import__('os').environ.get('OPENR2S_FONT','NotoSansCJK-Regular.ttc'),n)
def txt(x,y,s,n=26,c='#e7eef8',b=False):d.text((x,y),s,font=font(n,b),fill=c,anchor='lm')
mint='#78e9ce';gold='#ffd181';sub='#b7c9d9'
p=read(E/'best_params.json')
if num==2:
 obj='Water';title='娃哈哈纯净水    /    密封翻转';clip=6;start=30;repeat=1
 data=np.load(S/'fit/clip6.npz');xyz=data['world'];motion=data['motion'];count=len(xyz)
 vessel=read(S/'flip/case.json')['vessel']
 profile=np.array(vessel['profile_mm'])[:,::-1]
 assert count==151 and np.isfinite(xyz).all()
 tab(S/'particle_centre.csv',['source_frame','s','angle_rad','cx_m','cy_m','cz_m'],[[start+i,i/30,m[2],*v.mean(0)] for i,(m,v) in enumerate(zip(motion,xyz))])
 def points(i):
  a,b,t=motion[i];scale=2450
  v=np.full((620,884,3),[25,44,63],np.uint8)
  for x in range(42,885,50):cv.line(v,(x,20),(x,600),(33,54,74),1)
  for z in range(10,616,50):cv.line(v,(22,z),(862,z),(33,54,74),1)
  def pr(w):return np.int32(np.round([442,310]+w*[scale,-scale]))
  def rotate(rz):
   r,z=np.array(rz).T;z=z-vessel['pivot_mm']
   return pr(np.stack([a+(r*np.cos(t)+z*np.sin(t))*.001,b+(z*np.cos(t)-r*np.sin(t))*.001],1))
  wall=rotate(np.r_[profile,profile[::-1]*[-1,1]])
  assert np.all(wall>0) and np.all(wall<[884,620])
  cv.fillPoly(v,[wall],(36,64,88),cv.LINE_AA)
  cv.fillPoly(v,[rotate([[-16.6,202],[16.6,202],[16.6,218],[-16.6,218]])],(225,230,238),cv.LINE_AA)
  w=xyz[i];xy=pr(w[:,[0,2]]-[0,.2])
  for j in w[:,1].argsort()[::-1]:
   x,y=map(int,xy[j]);h=float(np.clip(.5-14*w[j,1],0,1))
   col=tuple(int(c) for c in np.array([26,79,153])+h*np.array([63,141,101]))
   cv.circle(v,(x,y),7,col,-1,cv.LINE_AA)
   cv.circle(v,(x-2,y-2),2,tuple(min(255,a+27) for a in col),-1,cv.LINE_AA)
  cv.polylines(v,[wall],True,(180,224,252),3,cv.LINE_AA)
  return Image.fromarray(v)
else:
 obj='Tissue' if num==3 else 'Shark';clip=p['clip'];start=p['first'];count=p['count'];repeat=6
 title='维达抽纸    /    纸角回弹' if num==3 else '绒布鲨鱼    /    尾部回弹'
 q=np.loadtxt(S/'states.csv',delimiter=',',skiprows=1);ms=np.loadtxt(E/'marks.csv',delimiter=',',skiprows=1)
fn=V/(obj+'_fit.mp4')
proc=subprocess.Popen([ffmpeg(),'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r','30','-i','-','-vf','scale=out_color_matrix=bt709,format=yuv420p','-c:v','libx264','-crf','16','-preset','veryfast','-threads','5','-movflags','+faststart','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709',str(fn)],stdin=subprocess.PIPE)
cap=movie(clip);cap.set(1,start)
def paste(src,cx,cy,w=884,h=620):
 a=ImageOps.contain(src,(w,h),Image.Resampling.LANCZOS);im.paste(a,(cx-a.width//2,cy-a.height//2))
for i in range(count):
 ok,img=cap.read();assert ok
 im=Image.new('RGB',(1920,1080),'#0d1723');d=ImageDraw.Draw(im)
 txt(44,52,title,40,gold,True)
 txt(790,52,'第 %02d 段    ·    '%clip+('原速    ·    条件仿真' if num==2 else '1/6 倍速    ·    拟合片段'),27)
 txt(1570,52,f'源帧  {start+i} / {start+count-1}',27,mint)
 txt(44,118,'实拍    /    '+['','','手持瓶身翻转','下压包装后松手','腹面朝上，尾部展开'][num],28,mint,True)
 if num==2:txt(1302,118,'内腔    /    粒子投影',28,gold,True)
 txt(694 if num==2 else 980,118,['','','Genesis DFSPH    /    液面重建','三维形变    /    抽口附近的纸张恢复','三维形变    /    尾部弯曲与回摆'][num],28,gold,True)
 raw=Image.fromarray(img[:,:,::-1])
 if num==2:raw=raw.crop((85,0,805,720))
 elif num==3:raw=raw.crop((202,0,1170,680))
 else:raw=raw.crop((0,70,720,1240))
 model=Image.open(R/('seq%03d.png'%i))
 if num==2:
  paste(raw,346,474,608,608);paste(model,960,474,608,608);paste(points(i).crop((132,0,752,620)),1574,474,608,608)
 else:
  paste(raw,480,474);paste(model,1428,474)
 d.line((42,808,1876,808),fill='#42566b',width=2);d.line((42,808,42+1834*i/(count-1),808),fill=mint,width=4)
 if num==2:
  cols=[('瓶体倾角',f'{np.rad2deg(motion[i,2]):.1f}°'),('有效腔体装量',f"{p['fill']*100:.1f}%"),('粒子质心相对支点高度',f'{(xyz[i,:,2].mean()-.2)*1000:+.1f} mm')]
  note='瓶身按固定支点转动。装量来自倒置静液面，蓝色为计算粒子，未对动态液面逐帧标定。'
 else:
  cols=[('实拍投影',f'{ms[i,3]:+.1f} px'),('模型投影',f'{q[i,4]:+.1f} px'),('偏差',f'{ms[i,6]:+.1f} px')]
  note=('纸张右角相对包装边角的水平位置。' if num==3 else '尾叉相对鼻尖的纵向位置，手仍在支撑躯干。')+'数值由单模态模型映射到实拍视角，右侧为独立观察机位。'
 for j,(name,val) in enumerate([('经过时间',f'{i/30:.3f} s')]+cols):
  txt(44+j*459,859,name,24,sub);txt(44+j*459,923,val,41,['white',mint,gold,'white'][j],True)
 txt(44,1015,note,26,sub)
 if i==count//2:im.save(E/'preview.jpg',quality=93)
 rgb=im.tobytes()
 for j in range(repeat):proc.stdin.write(rgb)
proc.stdin.close();assert proc.wait()==0;cap.release()
print(fn)
