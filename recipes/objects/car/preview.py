"""Diagnostic only: exact source and predicted state pairs, displayed at one-quarter speed."""
from media import *
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
@lru_cache(None)
def font(n,b=False):return ImageFont.truetype(__import__('os').environ.get('OPENR2S_FONT','NotoSansCJK-Regular.ttc'),n)
def label(x,y,s,n=28,c='#f2f5f8',b=False):d.text((x,y),s,font=font(n,b),fill=c,anchor='lm')
fn=D/'video/RX7_fit.mp4';ev=D/'evaluation'
st=np.loadtxt(ev/'mujoco_state.csv',delimiter=',',skiprows=1)[::40]
cp=np.loadtxt(ev/'comparison.csv',delimiter=',',skiprows=1)
a=np.loadtxt(ev/'rim.csv',delimiter=',',skiprows=1)[11:]
wb=read(ev/'best_params.json')['estimated_wheelbase_m'];mint='#78e9ce';gold='#ffd248'
p=subprocess.Popen([ff(),'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r','30','-i','-','-an','-vf','scale=out_color_matrix=bt709:out_range=tv','-c:v','libx264','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709',str(fn)],stdin=subprocess.PIPE)
c=video(2);c.set(1,98)
for k,s in enumerate(st):
 ok,f=c.read();assert ok
 im=Image.new('RGB',(1920,1080),'#0d1723');d=ImageDraw.Draw(im)
 label(42,55,'RX-7    /    回力释放验证',43,gold,True)
 label(660,57,'第 02 段    ·    实拍与仿真同步    ·    1/4 倍速    ·    拟合片段',29)
 label(1610,56,f'源帧  {k+98} / 136',28,mint)
 im.paste(Image.fromarray(f[:,:,::-1]),(0,117));im.paste(Image.open(R/f'drive/{k+1:03}.png'),(960,127))
 x,y=a[k,1:3];y+=117;d.ellipse((x-32,y-32,x+32,y+32),outline='#8effed',width=3)
 label(36,702,'实拍  /  后轮轮心跟踪',31,mint,True);label(993,702,'MuJoCo  /  双后轮驱动',31,gold,True)
 label(36,764,'补偿相机运动后，比较沿车身方向的位移',25)
 label(993,764,'独立机位，地面刻线间距 25 mm',25)
 d.line((40,808,1880,808),fill='#374757',width=2)
 for j,(key,val,tint) in enumerate([('经过时间',f'{s[0]:.3f} s','white'),('实拍位移',f'{cp[k,2]:.3f} 轴距',mint),('仿真位移',f'{s[1]/wb:.3f} 轴距',gold),('仿真速度',f'{s[4]*100:.2f} cm/s','white')]):
  label(42+j*470,853,key,26,'#b9c8d8')
  label(42+j*470,920,val,43,tint,True)
 label(42,1020,'仅评估松手至再次接触前的自由行程。轴距按模型估算，未实测弹簧力矩。',26,'#bdccda')
 for _ in range(4):p.stdin.write(im.tobytes())
 if k==18:im.save(ev/'preview.jpg',quality=92)
p.stdin.close();assert p.wait()==0;c.release()
cap=cv.VideoCapture(str(fn));ts=[];u=[];means=[]
while True:
 ok,f=cap.read()
 if not ok:break
 ts.append(cap.get(0)/1000);means.append(float(f.mean()))
 if (len(ts)-1)%4==0:u.append(cv.resize(f,(160,90),interpolation=cv.INTER_AREA))
assert len(ts)==156 and min(np.diff(ts))>.03 and min(means)>25 and f is None
dump(ev/'preview_check.json',dict(frames=len(ts),resolution=[cap.get(3),cap.get(4)],fps=cap.get(5),sha256=sha(fn),source_frame='98+floor(frame/4)',min_mean=min(means),max_mean=max(means),source_frames=len(u)))
cap.release();print('verified',fn)
