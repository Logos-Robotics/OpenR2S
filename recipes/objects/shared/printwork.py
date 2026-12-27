"""Generate printable UV assets. Unreadable regulatory panels are schematic."""
from batch import *
from PIL import Image,ImageDraw,ImageFont
import numpy as np
def font(n,face='msyhbd.ttc'):return ImageFont.truetype(os.environ.get('OPENR2S_FONT','NotoSansCJK-Regular.ttc'),n)
def put(x,y,text,n,col,face='msyhbd.ttc',**kw):d.text((x,y),text,font=font(n,face),anchor='mm',fill=col,**kw)
def star(x,y,r,shade):
 for j in range(3):
  for a in np.arange(24)*np.pi/12+j*.12:
   u=np.arange(42)*np.pi/21
   l=r*(1-.18*j);t=l*(.54+.48*np.cos(u));w=l*.15*np.sin(u)*(.9+.25*np.cos(u))
   pts=list(zip(x+np.cos(a)*t-np.sin(a)*w,y+np.sin(a)*t+np.cos(a)*w))
   color=['#b52957','#e14972','#f06e84'][j]
   d.polygon(pts,fill=color,outline='#a4345b',width=2)
   d.line((x,y,x+np.cos(a)*l*.93,y+np.sin(a)*l*.93),fill='#ff97a1',width=3)
 d.ellipse((x-r*.19,y-r*.19,x+r*.19,y+r*.19),fill='#852143')
 for i in range(146):
  a=i*2.4;rad=np.sqrt(i/146)*r*.18
  d.ellipse((x+rad*np.cos(a)-2,y+rad*np.sin(a)-2,x+rad*np.cos(a)+2,y+rad*np.sin(a)+2),fill='#fca250')
if num==2:
 im=Image.new('RGB',(3072,820),'#edece9');d=ImageDraw.Draw(im)
 for x in [768,2304]:
  for s in [-1,1]:
   for offset,col in [(0,'#f1cac7'),(38,'#e77762'),(75,'#c71b28'),(128,'#a91623')]:
    y=np.arange(249,821);u=1/(1+np.exp(-(y-499)/66))
    pts=list(zip(x+s*(515-386*u+offset),y));d.polygon(pts+[(x+s*486,821),(x+s*486,248)],fill=col)
  if x==768:
   put(x,216,'娃哈哈',192,'#ab1022','simkai.ttf',stroke_width=4,stroke_fill='#ab1022')
   put(x,377,'饮 用 纯 净 水',59,'#202327')
   put(x,677,'净含量',41,'#211f22');put(x,739,'596 mL',50,'#211f22','arialbd.ttf')
  else:
   put(x,201,'Wahaha',179,'#af1325','timesbd.ttf',stroke_width=3,stroke_fill='#a30019')
   put(x,339,'PURIFIED WATER',54,'#141620','arialbd.ttf');put(x,410,'FOR DRINKING',48,'#141620','arialbd.ttf')
  put(x+327,116,'®',42,'#a11529')
 for x in [1536,0,3072]:
  put(x,144,'饮用纯净水',39,'#383439')
  for j in range(12):
   d.line((x-180,204+j*26,x+163-12*(j%5),204+j*26),fill='#55505a',width=6)
  for k in range(-43,44):
   if (k*k+7*k+17)%11<6:d.line((x+4*k,549,x+4*k,691),fill='#14171b',width=2+(k%3))
  put(x,731,'6 902083 881405',31,'#151721','arial.ttf')
 im.save(A/'sleeve.png')
elif num==3:
 for is_top in [False,True]:
  W,H=1600,900
  y,x=np.mgrid[0:H,0:W];w=x/W;t=y/H
  val=np.clip(.73*w+.32*(1-t)+.22*np.sin(5*w-2*t)-.09,0,1)
  if is_top:val=np.clip(.6+.4*val,0,1)
  rgb=np.stack([5+7*val,38+135*val,107+114*val],-1);im=Image.fromarray(rgb.astype('uint8'));d=ImageDraw.Draw(im,'RGBA')
  for j in range(24):
   line=[(i,round(860-540*(i/W)**2+13*j)) for i in range(W)]
   d.line(line,fill=(242,111,177,77) if j<5 else (245,225,244,22),width=15)
  if not is_top:
   star(1420,478,505,0)
   for r in [295,324,365,410,475,555]:
    d.ellipse((320-r,430-r,320+r,430+r),outline=(198,236,255,30),width=7)
   for off,col in [(0,'#ebe4c3'),(10,'#2c3d72'),(18,'#132052')]:d.ellipse((93+off,104+off,534-off,501-off),fill=col)
   for j in range(5):
    a=-2.5+j*.51
    d.line((312,259,312+114*math.cos(a),259+101*math.sin(a)),fill='white',width=11)
    x=312+114*math.cos(a);y=259+101*math.sin(a);d.ellipse((x-15,y-16,x+15,y+17),fill='white')
   put(313,323,'Vinda',119,'white','arialbd.ttf');put(313,420,'维 达',53,'white')
   put(324,640,'超韧',99,'white');put(530,656,'Strong',43,'white','arialbi.ttf')
   put(345,762,'湿 水 不 易 破',53,'#dcedff')
   for r in (8,16,27):d.ellipse((860-r,252-r,860+r,252+r),fill=(255,255,255,70))
  else:
   star(1635,61,315,0)
   d.polygon([(0,699),(493,673),(520,755),(0,782)],fill='#a0386e')
   put(274,620,'超韧纸面巾',74,'white');put(265,727,'130抽 × 3层',47,'white')
   d.ellipse((523,542,772,792),fill='#fff1b8',outline='#ffce58',width=15);put(646,645,'韧性提升',39,'#805c35');put(646,704,'20%',45,'#805c35')
  im.save(A/('top.png' if is_top else 'wrap.png'))
