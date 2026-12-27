from studio import *
from movie import text,green,bg,grey,ink,gold
from concurrent.futures import ThreadPoolExecutor
from collections import deque
import subprocess
@lru_cache(None)
def measured():return metrics(cloth())
def fields(i,ch,j,d):
 if j<82:title='对准纸张上缘'
 elif j<110:title='夹住中央一小块纸面'
 elif j<173:title='上提，纸角向下弯折'
 elif j<205:title='交叠处带起下一张'
 elif j<264:title='第一张抽离，下一张留在抽口'
 elif j<341:title='提起并移开纸巾'
 elif j<382:title='夹爪往返，纸尾滞后'
 else:title='夹爪停止，纸尾回摆'
 m=measured()[j]
 return title, (('上提距离',f'{m[0]:.1f} mm','下一张露出',f'{m[1]:.1f} mm') if j<264 else ('两角平均下垂',f'{m[2:4].mean():.1f} mm','纸尾相对夹点 ΔY',f'{m[5]:+.1f} mm'))
def view(i,ch,j,d,wide):
 if wide:return stage.view(3,4,j,d,True)
 x,y,z=d['pin'];s=d['feed']
 if j<173:return (24,12,[-3,0,101+.52*s],196+.81*s)
 if j<251:return (59,9,[-3,4,106+.48*s],220+.84*s)
 if j<330:return (18,12,[x*.72,y*.72,z-93],337)
 return (69,8,[x,y,z-74],292)
def ready():
 movie.stage=scene;movie.fields=fields;movie.out=out;movie.view=view
 movie.note=lambda *a:'单张薄片动力学   /   理想夹持，交叠牵引为等效模型'
 movie.newtitles[3]='单张纸巾的弯曲与回摆'
 assemble.out=out;assemble.R=cache
 assemble.newtitles=movie.newtitles
 stage.texture();pack();cloth();links(3,True);measured()
def closeup(j):
 d,a,g=scene(3,4,j);x,y,z=d['pin'];m=measured()[j];s=d['feed']
 if j<262:
  center=[x,y,103+.5*s];span=194+.92*s
  keys=[(12,9,center,span),(82,8,center,span*.914)]
 else:
  center=[x,y,z-74]
  keys=[(4,8,center,290),(82,6,center,263)]
 im=Image.new('RGB',(1920,1080),bg)
 dr=ImageDraw.Draw(im)
 text(dr,32,52,'单张纸巾',36,ink,True)
 text(dr,228,55,'薄片动力学仿真',25,green,True)
 text(dr,1882,54,'PiPER V100     /     '+f'{j/30:05.2f} s',25,grey,True,'rm')
 for k,(left,w) in enumerate([(28,964),(1008,884)]):
  im.paste(Image.fromarray(draw(g,keys[k],w,808,3,1.35)),(left,104))
  dr.rounded_rectangle((left+16,122,left+111,166),radius=7,fill='#203746')
  text(dr,left+64,143,['正面','侧面'][k],21,ink,True,'mm')
 dr.line((28,931,1892,931),fill='#355062',width=3);dr.line((28,931,28+int((j-95)/354*1864),931),fill=green,width=3)
 title,_=fields(3,4,j,d)
 text(dr,32,978,title,31,ink,True)
 text(dr,32,1036,'给定夹爪轨迹   /   纸面弯曲、重力和阻尼参与求解',21,grey)
 for left,l,v in [(880,'两角平均下垂',f'{m[2:4].mean():.1f} mm'),(1234,'下一张露出',f'{m[1]:.1f} mm'),(1572,'纸尾相对夹点 ΔY',f'{m[5]:+.1f} mm' if j>=207 else '尚未完全抽离')]:
  text(dr,left,973,l,21,grey);text(dr,left,1025,v,29,green,True)
 return np.asarray(im)
def dual():
 cmd=[common.ff(),'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r','30','-i','-','-an','-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-c:v','libx264','-bf','0','-preset','veryfast','-threads','4','-crf','15','-g','60','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-movflags','+faststart',str(dest/'detail.mp4')]
 p=subprocess.Popen(cmd,stdin=subprocess.PIPE);q=deque()
 with ThreadPoolExecutor(max_workers=4) as pool:
  for j in range(95,450):
   q.append(pool.submit(closeup,j))
   if len(q)>=7:p.stdin.write(q.popleft().result().tobytes())
  while q:p.stdin.write(q.popleft().result().tobytes())
 p.stdin.close();assert p.wait()==0
def test():
 pics=[]
 for j in [132,187,272,362,381,447]:
  im=closeup(j) if j in [132,272,381] else movie.section(3,4,j,450)
  pics.append(cv.resize(im,(712,400),interpolation=cv.INTER_AREA))
 cv.imwrite(str(cache/'test.jpg'),np.vstack([np.hstack(pics[i:i+2]) for i in [0,2,4]])[:,:,::-1],[1,95])
if __name__=='__main__':
 ready()
 if 'test' in sys.argv:test()
 if 'render' in sys.argv:
  movie.encode(3,True);dual()
 if 'assemble' in sys.argv:
  shutil.copyfile(common.R/'first3.mp4',cache/'first3.mp4')
  assemble.run(3)
