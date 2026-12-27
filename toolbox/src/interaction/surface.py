"""Procedural UV materials for simulation. Unreadable copy is represented by type marks."""
from PIL import Image, ImageFont, ImageDraw
import numpy as np
from pathlib import Path


def paint(dest):
    fonts=next(p for p in [Path("/usr/share/fonts/truetype/dejavu"),Path("C:/Windows/Fonts")] if p.is_dir())
    def font(kind,size):
        family=["DejaVuSans.ttf","DejaVuSans-Bold.ttf","DejaVuSerif.ttf"] if fonts.name=="dejavu" else ["arial.ttf","arialbd.ttf","times.ttf"]
        return ImageFont.truetype(str(fonts/family[kind]),size)
    w,h=4096,1654
    rng=np.random.default_rng(140)
    img=Image.new("RGB",(w,h),"#282636")
    d=ImageDraw.Draw(img)
    cream="#faf6eb"
    ink="#27222f"
    silver="#dbd6de"
    def text(x,y,s,n,c=cream,f=0,anchor="mm"):
        d.text((x,y),s,font=font(f,n),fill=c,anchor=anchor)
    def fine(x,y,n,width,l=23):
        # Abstract microprint instead of guessed ingredients or dosing.
        for j in range(n):
            L=width*(.66 if j%6==5 else 1.)
            p=x
            while p<x+L-12:
                stop=min(p+int(rng.integers(12,89)),x+L)
                for m in range(p,int(stop),6):
                    d.rectangle((m,y+j*l-int(rng.integers(6,14)),m+3,y+j*l),fill="#afaaba")
                p=stop+11
    for center in (1024,3072):
        # Midnight wrap, warm paper, small foil brand and moon medallion.
        text(center,173,"JJFLY",97,cream,1)
        d.line((center-142,231,center+142,231),fill="#948592",width=3)
        x=center-527
        d.rounded_rectangle((x,313,x+1054,1394),radius=6,fill=cream)
        text(center,434,"XR® MELATONIN",99,ink,1)
        text(center,548,"TABLETS",99,ink,1)
        d.line((center-357,635,center+357,635),fill="#897688",width=2)
        for j in [-1,1]:d.ellipse((center+362*j-5,630,center+362*j+5,640),fill="#877285")
        if center==1024:
            text(x+52,755,"Per 100g contains",38,ink,1,"lm")
            text(x+52,901,"Vitamin B₆",45,ink,1,"lm")
            text(x+52,1027,"Melatonin",45,ink,1,"lm")
            d.line((x+52,1100,x+393,1100),fill="#776a76",width=2)
        else:
            text(x+54,748,"XR",82,ink,1,"lm")
            for row in (850,930,1010):
                d.line((x+50,row,x+377,row),fill="#776a76",width=3)
                d.line((x+50,row-20,x+220,row-20),fill="#776a76",width=5)
        u,v=x+766,939
        for r,c in [(238,ink),(228,"#917088"),(220,"#dfc7b8"),(214,"#22192d"),(193,"#493451"),(184,"#211a30")]:
            d.ellipse((u-r,v-r,u+r,v+r),fill=c)
        for _ in range(115):
            a=rng.uniform(0,6.283)
            dist=180*rng.random()**.5
            p,q=u+dist*np.cos(a),v+dist*np.sin(a)
            size=rng.choice([1,1,2,3])
            d.ellipse((p-size,q-size,p+size,q+size),fill="#c3a2c0")
        d.ellipse((u-141,v-145,u+155,v+153),fill="#b5769e")
        d.ellipse((u-163,v-185,u+108,v+84),fill="#211a30")
        for j in range(4):
            d.arc((u-128+j*10,v-185+j*13,u+151-j*4,v+145-j*11),start=319,end=144,fill="#e1add1",width=4)
        for xx,yy,sz in [(u-52,v-63,26),(u+53,v-110,10),(u+80,v+93,13),(u-4,v+122,8)]:
            d.polygon([(xx,yy-sz),(xx+4,yy-4),(xx+sz,yy),(xx+4,yy+4),(xx,yy+sz),(xx-4,yy+4),(xx-sz,yy),(xx-4,yy-4)],fill=cream)
        for _ in range(220):
            a=rng.uniform(-.9,2.12)
            dist=rng.uniform(126,158)
            px,py=u+dist*np.cos(a),v+dist*np.sin(a)
            d.ellipse((px-2,py-2,px+2,py+2),fill="#eac0cd")
        text(x+992,1240,"Net: 25g",49,ink,1,"rm")
        text(x+992,1321,"0.25g / tablet × 100 tablets",36,ink,0,"rm")
        text(center,1521,"Health Function: helps improve sleep",36,silver)
    for x in [34,1583,2075,3627]:
        for j in range(5):
            y=140+j*275
            d.rectangle((x,y,x+182,y+17),fill=silver)
            fine(x,y+59,8,416)
    d.line((2048,30,2048,1620),fill="#54505d",width=4)
    img.save(dest/"label.png",optimize=True)
    # A deterministic oak laminate with broad streaks and hairline grain.
    x=np.linspace(0,7,2048,dtype=np.float32)[None,:]
    y=np.linspace(0,7,1024,dtype=np.float32)[:,None]
    warp=y+.027*np.sin(x*2.2+y*8)+.025*np.sin(x*.91+y*3)+.006*np.sin(x*3.3-y*10)
    grain=np.sin(44*warp+.74*np.sin(133*warp))*.38+.07*np.cos(287*warp)
    grain+=.51*np.sin(15*warp)+.33*np.sin(7*warp+np.sin(x))
    grain+=.5*rng.normal(size=warp.shape)
    a=np.stack([191+11*grain,145+13*grain,97+12*grain],axis=-1)
    Image.fromarray(np.uint8(np.clip(a,0,255))).save(dest/"oak.png")
