"""Merge Blender's per-link GLB tracks and export two isolated mechanism sweeps."""
from media import *
import struct
from scipy.interpolate import PchipInterpolator
out=D/'assets'
def load(path):
 b=path.read_bytes();n=struct.unpack_from('<I',b,12)[0];return json.loads(b[20:20+n]),b[28+n:]
def save(path,j,blob):
 j['buffers'][0]['byteLength']=len(blob);js=json.dumps(j,separators=(',',':')).encode()
 js+=b' '*(-len(js)%4)
 path.write_bytes(struct.pack('<4sIII4s',b'glTF',2,28+len(js)+len(blob),len(js),b'JSON')+js+struct.pack('<I4s',len(blob),b'BIN\0')+blob)
p=out/'RX7_roll.glb';j,blob=load(p);ch=[];sam=[]
for clip in j['animations']:
 for a in clip['channels']:ch.append(dict(target=a['target'],sampler=a['sampler']+len(sam)))
 sam.extend(clip['samplers'])
assert len(ch)==5
j['animations']=[dict(name='Release_98_136',samplers=sam,channels=ch)]
save(p,j,blob)
for label,names,frames,angles in [('Hatch',['Tailgate'],[0,35,42,48,54,129,138,144,150,174],[0,0,9,36,43,43,38,26,0,0]),('Headlights',['Lamp_L','Lamp_R'],[0,51,54,56,90],[0,0,-12,-27,-27])]:
 j,blob=load(out/'RX7_FD3S_132.glb')
 def add(a,kind):
  global blob
  ar=np.array(a,dtype='<f4');j['bufferViews'].append(dict(buffer=0,byteOffset=len(blob),byteLength=ar.nbytes));blob+=ar.tobytes()
  acc=dict(bufferView=len(j['bufferViews'])-1,componentType=5126,count=len(ar),type=kind)
  if kind=='SCALAR':acc.update(min=[float(ar.min())],max=[float(ar.max())])
  j['accessors'].append(acc);return len(j['accessors'])-1
 ids=[next(i for i,n in enumerate(j['nodes']) if n['name']==tag) for tag in names]
 t=np.arange(frames[-1]+1);a=np.deg2rad(PchipInterpolator(frames,angles)(t))/2
 # Blender's local Y hinge corresponds to glTF -Z.
 inp=add(t/30,'SCALAR');rot=add(np.c_[np.zeros((len(t),2)),-np.sin(a),np.cos(a)],'VEC4')
 j['animations']=[dict(name=label+'_estimated',channels=[dict(sampler=0,target={'node':i,'path':'rotation'}) for i in ids],samplers=[dict(input=inp,output=rot,interpolation='LINEAR')])]
 save(out/('RX7_'+label+'.glb'),j,blob)
