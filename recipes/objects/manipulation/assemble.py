"""Mux once, copy fourth chapter bitstream. Decode and compare every frame independently."""
from movie import *
import hashlib
def run(i):
 new=out(i)/'new.mp4';primary=out(i)/'four_stages.mp4'
 clip,start,n=spec(i,False);m=spec(i,True)[-1]
 names=['真实交互','仿真环境','PiPER 同动作复现','新动作仿真 · '+newtitles[i]]
 meta=';FFMETADATA1\n';chapters=[]
 for j,name in enumerate(names):
  a=n*j;b=a+(n if j<3 else m)
  meta+=f'[CHAPTER]\nTIMEBASE=1/30\nSTART={a}\nEND={b}\ntitle={name}\n'
  chapters.append(dict(index=j+1,title=name,start_frame=a,end_exclusive=b,start_s=a/30,end_s=b/30))
 dump(out(i)/'chapters.json',chapters)
 path=R/f'chapters{i}.txt';path.write_text(meta,encoding='utf8')
 li=R/f'join{i}.txt';li.write_text(''.join(f"file '{f.as_posix()}'\n" for f in [R/f'first{i}.mp4',new]),encoding='utf8')
 subprocess.run([ff(),'-v','error','-y','-f','concat','-safe','0','-i',str(li),'-i',str(path),'-map','0:v','-map_chapters','1','-map_metadata','1','-c:v','copy','-movflags','+faststart','-an',str(primary)],check=True)
 def decode(p):
  c=cv.VideoCapture(str(p));assert (c.get(3),c.get(4),c.get(5))==(1920.,1080.,30.)
  while True:
   ok,f=c.read()
   if not ok:break
   yield c.get(0)/1000,f
  c.release()
 times=[];means=[];deltas=[];oldpic=None;matched=0;stand=decode(new);dif=[];table=[]
 sampleframes=[[.15,.34,.54,.77,.95]]*3+[[.143,.344,.55,.714,.894] if i!=2 else [.119,.27,.58,.791,.968]]
 grid=Image.new('RGB',(1600,852),bg);dr=ImageDraw.Draw(grid)
 indexes={min(a['end_exclusive']-1,a['start_frame']+round(q*(a['end_exclusive']-a['start_frame']))):(a['index']-1,x) for a,marks in zip(chapters,sampleframes) for x,q in enumerate(marks)}
 hero=[0,326,509,323,248][i]
 for j,(t,f) in enumerate(decode(primary)):
  times.append(t);ch=min(j//n,3);k=j-ch*n
  table.append([j,t,ch+1,k,start+k if ch<3 else '',k/30])
  if j in indexes:
   y,x=indexes[j];grid.paste(Image.fromarray(cv.resize(f,(316,178),interpolation=cv.INTER_AREA)[:,:,::-1]),(x*320,y*213))
   text(dr,x*320+6,y*213+193,f'0{y+1}    {t:05.2f} s',15,green,True)
  if ch==3:
   ts,other=next(stand);assert abs(ts-k/30)<.0001
   assert np.array_equal(other,f),(j,k)
   matched+=1
   if k==hero:cv.imwrite(str(out(i)/'cover.jpg'),f,[1,96])
  p=cv.resize(f[116:936],(200,90),interpolation=cv.INTER_AREA)
  means.append(float(p.mean()))
  if oldpic is not None and k>0:deltas.append([j,float(cv.absdiff(p,oldpic).mean())])
  oldpic=p
 assert next(stand,None) is None and matched==m and len(times)==3*n+m
 assert max(abs(np.array(times)-np.arange(len(times))/30))<.0002 and min(means)>18
 grid.save(out(i)/'sequence.jpg',quality=93)
 tab(out(i)/'time.csv','main_index pts_s chapter chapter_frame source_frame elapsed_s'.split(),table)
 rows={}
 for p in [primary,new]:
  raw=p.read_bytes()
  assert raw.index(b'moov')<raw.index(b'mdat')
  mdata=subprocess.run([ff(),'-hide_banner','-i',str(p)],stderr=subprocess.PIPE).stderr.decode('utf8','replace')
  lines=[line.strip() for line in mdata.splitlines() if 'Stream #' in line or 'Chapter #' in line]
  assert 'yuv420p' in mdata and 'bt709' in mdata and 'Audio:' not in mdata
  if p==primary:assert mdata.count('Chapter #')==4
  rows[p.name]=dict(sha=sha(p),streams=lines)
 report=dict(files=rows,frames=len(times),fourth_equals_standalone=matched,source=dict(clip=clip,first=start,last=start+n-1,rate=30),format='1920x1080 30fps AVC yuv420p BT709 faststart silent',pts_error=max(abs(np.array(times)-np.arange(len(times))/30)),luma_proxy_range=[min(means),max(means)],largest_picture_changes=sorted(deltas,key=lambda a:-a[1])[:10],identical_sampled_picture_frames=[j for j,v in deltas if v==0],note='adjacent scene-only pixels at 200x90, holds and stationary frames allowed, no chapter boundaries')
 dump(out(i)/'decode.json',report);print(i,len(times),matched,len(report['identical_sampled_picture_frames']),flush=True)
if __name__=='__main__':
 for i in range(1,5):run(i)
