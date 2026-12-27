from pathlib import Path
import os,sys,json,math,hashlib,csv
here=Path(__file__).resolve().parent
root=Path(__import__('os').environ.get('OPENR2S_WORK','work')).resolve()
base=root/'delivery/objects'
D=base/'B';R=root/'records/objects/B'
def old(i):return base/('OBJ0%d'%i)/('v04' if i==1 else 'v01')
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False,default=lambda v:v.tolist()),encoding='utf8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def tab(p,head,rows):
 with p.open('w',encoding='utf-8-sig',newline='') as f:csv.writer(f).writerows([head]+list(rows))
def out(i):
 p=D/('OBJ0%d'%i);p.mkdir(parents=True,exist_ok=True);return p
def bpyinit():

 os.environ['BLENDER_USER_RESOURCES']=str(R/'bpy')
 import bpy
 return bpy
def ff():
 import imageio_ffmpeg
 return imageio_ffmpeg.get_ffmpeg_exe()
