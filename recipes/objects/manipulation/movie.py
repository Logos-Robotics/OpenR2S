from stage import *
import subprocess,time,os
from PIL import Image,ImageDraw,ImageFont,ImageOps
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
ink='#F2F6F7';green='#72E3C6';grey='#ADBCCB';gold='#FFD386';bg='#101A25'
names=['','RX-7 回力车','娃哈哈纯净水','维达超韧抽纸','毛绒鲨鱼']
oldtitles=['','蓄力与释放','密封翻转','下压与回弹','折尾与恢复']
newtitles=['','坡顶推送','开盖与倒水','单张抽取','双臂收纳']
@lru_cache(80)
def font(n,b=False):return ImageFont.truetype(__import__('os').environ.get('OPENR2S_FONT','NotoSansCJK-Regular.ttc'),n)
def text(d,x,y,s,size=28,col=ink,b=False,anchor='lm'):
 d.text((x,y),s,font=font(size,b),fill=col,anchor=anchor)
@lru_cache(None)
def balance():return np.loadtxt(out(2)/'balance.csv',delimiter=',',skiprows=1)
def fields(i,ch,j,d):
 t=j/30;new=ch==4
 def select(*opts):return next(s for a,s in opts if t<a)
 if not new:
  if i==1:
   what=select((1.34,'车头接触前'),(2.84,'后移蓄力'),(3.27,'松开车头'),(4.55,'回力驱动前行'),(10,'自由段结束'))
   values=('相对初始位置',f"{d['pos'][0]-68:+.0f} mm",'释放后车速',f"{d['v']*100:.1f} cm/s" if 98<=j<=136 else '—')
  elif i==2:
   what=select((.24,'正立'),(2.41,'瓶身翻转'),(3.3,'倒置回稳'),(10,'倒置静置'))
   values=('瓶身倾角',f"{d['angle']:.1f}°",'估计装量','272 mL')
  elif i==3:
   what=select((.60,'手指靠近'),(1.89,'第一次按压'),(2.38,'回弹'),(3.34,'再次按压'),(3.9,'松手恢复'),(10,'恢复静止'))
   values=('等效压入量',f"{max(0,d['q']*11):.1f} mm",'露纸高度基准','88 mm')
  else:
   what=select((1.15,'扶住尾柄'),(2.38,'尾部向腹面弯折'),(4.00,'保持折叠'),(4.5,'松开尾部'),(10,'尾部回稳'))
   values=('等效弯角',f"{162*d['q']:+.1f}°",'参考全长','55 cm')
  if ch==1:
   clip,start,count=spec(i,False)
   values=('源片时间',f'{(start+j)/30:.2f} s','实拍帧号',f'{start+j:04d}')
  return what,values
 if i==1:
  what=select((1.55,'对准车身两侧'),(2.16,'夹紧车身'),(3.69,'竖直提车'),(6.21,'搬至坡顶平台'),(7.5,'四轮落地'),(8.16,'松开并抬爪'),(9.42,'对准车尾推块'),(10.50,'向坡道推送'),(11.38,'重力驱动下坡'),(11.72,'驶入缓冲区'),(12.88,'挡块缓冲，夹爪撤回'),(30,'坡底停稳'))
  return what,('底盘参考高度',f"{max(0,d['pos'][2]):.1f} mm",'水平速度',f"{d['v']:.2f} m/s" if j>=282 else '搬运中')
 if i==2:
  what=select((.86,'A 臂夹住瓶身'),(1.92,'B 臂夹住瓶盖'),(3.7,'第一次逆时针旋拧'),(5.88,'松爪回腕，重新夹紧'),(7.66,'第二次逆时针旋拧'),(9.84,'再次回腕，重新夹紧'),(11.62,'第三次旋拧，螺纹脱扣'),(12.39,'沿瓶轴提盖'),(13.60,'B 臂移开瓶盖'),(14.66,'A 臂提瓶'),(16.0,'瓶口转向玻璃杯'),(18.54,'向杯中倒水'),(19.75,'回正空瓶'),(20.73,'放回桌面'),(30,'松开瓶身，完成转移'))
  if j<408:return what,('瓶盖累计转角',f"{d['theta']:.1f}°",'螺纹升程',f"{6.4*d['theta']/360:.2f} mm")
  return what,('瓶身倾角',f"{d['angle']:.1f}°",'杯内仿真水量',f"{balance()[d['flow'],5]:.1f} mL")
 if i==3:
  what=select((2.72,'对准外露纸张'),(3.84,'夹紧纸张上缘'),(5.70,'平稳上提'),(6.84,'交叠区带出下一张'),(9.55,'第一张分离并提起'),(13.31,'横移单张纸巾'),(30,'第二张留在抽口'))
  return what,('第一张上提',f"{d['feed']:.1f} mm",'第二张露出',f"{feeds()[j,4]:.1f} mm")
 what=select((2.25,'对准胸鳍与尾柄'),(3.5,'双臂同步夹紧'),(6.43,'两点承托并抬升'),(10.55,'跨过收纳筐前沿'),(13.1,'缓慢放入筐内'),(13.93,'同步松爪'),(30,'双臂撤回，完成收纳'))
 return what,('抬升高度',f"{d['pos'][2]-15:.0f} mm",'水平搬运距离',f"{d['pos'][1]:.0f} mm")
def note(i,ch,j):
 if ch==1:return '实拍原速   /   无力传感记录'
 if ch==2:return ['','松手前为估计回放，松手后为 MuJoCo 仿真','固定支点   /   透明水体按 DFSPH 粒子重建','等效压入与纸张回弹，未测接触力','弯折姿态估计与单模态回弹'][i]
 if ch==3:return ['','前段动作重定向  ·  释放后自由滚动','单臂理想夹持  ·  瓶身按给定角度翻转','卸载回弹拟合  ·  压入量为估计','尾柄动作重定向  ·  柔性变形近似'][i]
 return ['','理想夹持  ·  车尾接触推送  ·  未上弦','螺旋副约束  ·  理想夹持  ·  未验证扭矩' if j<408 else '开口 DFSPH  ·  水量按粒子中心统计','交叠牵引模型  ·  未实测纸间摩擦','理想双点夹持  ·  下垂为近似形变'][i]
def titlecard(i,ch,j,n,d):
 im=Image.new('RGB',(1920,1080),bg);dr=ImageDraw.Draw(im)
 text(dr,32,50,'REAL2SIM',33,green,True);text(dr,253,51,'V6',23,grey,True)
 for z,k in enumerate(['真实交互','仿真环境','机械臂同动作','机械臂新动作'],1):
  x=448+(z-1)*371;active=z==ch
  text(dr,x,51,f'0{z}',24,green if active else '#6D8599',True)
  text(dr,x+55,49,k,30 if active else 27,ink if active else grey,active)
  if active:dr.rectangle((x,92,x+270,95),fill=green)
 dr.line((32,952,1888,952),fill='#415360',width=4);dr.line((32,952,32+round(1856*(j+1)/n),952),fill=green,width=4)
 what,(a,b,c,e)=fields(i,ch,j,d)
 text(dr,32,992,what,32,ink,True);text(dr,32,1042,note(i,ch,j),22,grey)
 for x,label,val in [(813,a,b),(1215,c,e), (1635,'本段时间',f'{j/30:.2f} s')]:
  text(dr,x,990,label,21,grey);text(dr,x,1037,val,31,green if x!=1635 else ink,True)
 return im,dr
def pane(dr,x,title,w=930):
 dr.rounded_rectangle((x+13,134,x+min(w-20,43+int(dr.textlength(title,font=font(21,True)))),181),radius=8,fill='#182C3A')
 text(dr,x+26,156,title,21,ink,True)
def section(i,ch,j,n,src=None,aa=1.32):
 if ch==1:d,arms=plan(i,False,j)
 else:d,arms,g=stage(i,ch,j)
 im,dr=titlecard(i,ch,j,n,d)
 if ch<=2:
  if ch==1:
   raw=Image.fromarray(src[:,:,::-1])
   if i==4:raw=raw.crop((0,0,raw.width,raw.height))
   photo=ImageOps.contain(raw,(1280,820),Image.Resampling.LANCZOS)
   if i==4:
    backdrop=ImageOps.fit(raw,(1280,820));blur=cv.GaussianBlur(np.asarray(backdrop.resize((100,65))),(23,23),12)
    im.paste(Image.fromarray((blur*.39).astype('uint8')).resize((1280,820)),(28,116))
   im.paste(photo,(668-photo.width//2,526-photo.height//2))
  else:
   yaw,el,target,span=view(i,ch,j,d,True)
   key=(yaw+13*(j/n-.46),el+6,target,span*(1.37 if i in [2,3] else 1.08))
   im.paste(Image.fromarray(draw(g,key,1280,820,i,aa)),(28,116))
  x=1350;tag='源片 %02d   /   原速'%spec(i,False)[0] if ch==1 else '三维仿真   /   原速'
  text(dr,x,192,'OBJ 0%d     /     '%i+tag,24,green,True)
  text(dr,x,265,names[i],42,ink,True)
  text(dr,x,339,oldtitles[i],35,gold,True)
  dr.line((x,398,1868,398),fill='#384D5D',width=2)
  intro=['',['后推车身，为回力机构蓄力','松手后观察车辆前行','再次接触前结束自由段'],['手持瓶身做半圈翻转','观察水体向瓶口移动','瓶盖保持封闭'],['重复下压软包装','观察纸角相对包装边缘移动','松手后纸张恢复'],['尾部向腹面弯折','保持弯曲后逐步松手','观察尾柄与尾鳍回摆']][i]
  sim=['',['车体与四轮独立建模','以桌面纹理补偿镜头移动','双后轮施加等效回力矩'],['按画面估计瓶身倾角','1,400 个流体粒子','瓶体平移未纳入求解'],['纸张与包装的等效响应','压入深度为建模假设','卸载后独立积分'],['按弧长弯曲尾部','释放后按等效弯曲模式恢复','未模拟床垫局部下陷']][i]
  for k,s in enumerate(intro if ch==1 else sim):
   text(dr,x,482+82*k,str(k+1).zfill(2),22,green,True);text(dr,x+57,481+82*k,s,25,ink)
  start=spec(i,False)[1];text(dr,x,816,'源帧映射',22,grey)
  text(dr,x,872,f'{start+j:04d}    /    {start+n-1:04d}',33,ink,True)
 else:
  for k in [0,1]:
   wide=k==0;key=view(i,ch,j,d,wide);x=24+944*k
   cut=not wide and ch==4 and i==2 and 114<=j<332
   if cut:
    newobj=obj(i,True,j,d,True);gg=newobj+g[len(newobj):]
   else:gg=g
   im.paste(Image.fromarray(draw(gg,key,928,820,i,aa)),(x,116))
   name=('PiPER V100   /   '+('双臂' if len(arms)==2 else '单臂')+' · '+('同动作复现' if ch==3 else '新动作仿真')) if wide else (names[i]+'   /   '+(oldtitles[i] if ch==3 else newtitles[i]))
   if cut:name='局部剖视   /   外螺纹橙色，内螺纹绿色'
   pane(dr,x,name)
   if cut:
    dr.rounded_rectangle((1000,868,1450,912),radius=6,fill='#182C3A')
    text(dr,1014,890,'右旋    /    假设导程 6.4 mm 每圈',22,ink)
 return np.asarray(im)
def encode(i,new):
 o=out(i);clip,start,n=spec(i,new)
 fn=o/'new.mp4' if new else R/f'first{i}.mp4'
 cmd=[ff(),'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r','30','-i','-','-an','-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-c:v','libx264','-bf','0','-preset','veryfast','-threads','4','-crf','15','-g','60','-force_key_frames',f'expr:gte(n,n_forced*{n})','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-movflags','+faststart',str(fn)]
 p=subprocess.Popen(cmd,stdin=subprocess.PIPE);tic=time.time()
 with ThreadPoolExecutor(max_workers=4) as ex:
  for ch in ([4] if new else [1,2,3]):
   if ch==1:
    m=read(old(i)/'manifest.json')[clip-1];v=Path(os.environ.get('V6_VIDEOS',str(Path('data')/'videos')))/m['file']
    assert sha(v)==m['sha256'];cap=cv.VideoCapture(str(v));cap.set(1,start)
   else:stage(i,ch,0);texture()
   q=deque()
   for j in range(n):
    src=None
    if ch==1:ok,src=cap.read();assert ok
    q.append(ex.submit(section,i,ch,j,n,src))
    if len(q)>=7:p.stdin.write(q.popleft().result().tobytes())
    if j%120==0:print(i,ch,j,round(time.time()-tic,1),flush=True)
   while q:p.stdin.write(q.popleft().result().tobytes())
   if ch==1:cap.release()
 p.stdin.close();assert p.wait()==0;print('encoded',fn,round(time.time()-tic,2))
if __name__=='__main__':
 for arg in sys.argv[1:]:encode(int(arg[0]),arg[1]=='4')
