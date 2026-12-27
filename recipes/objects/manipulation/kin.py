from pathlib import Path
from functools import lru_cache
import numpy as np,json,sys
HERE=Path(__file__).resolve().parent
ROOT=Path(__import__('os').environ.get('OPENR2S_WORK','work')).resolve()
A=Path(__import__('os').environ.get('OPENR2S_PIPER',str(ROOT/'data/piper')))
R7=A.parent
OUT=ROOT/'delivery/piper'
from xml.etree import ElementTree as ET
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from pathlib import Path
import hashlib
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
urdf=A/'piper_description_v100.urdf'
if not urdf.is_file():
    raise FileNotFoundError('Set OPENR2S_PIPER to the PiPER V100 URDF and DAE directory')
tree=ET.parse(urdf)
vec=lambda s:np.fromstring(s,sep=' ')
def origin(e):
    T=np.eye(4)
    T[:3,:3]=Rotation.from_euler('xyz',vec(e.attrib['rpy'])).as_matrix()
    T[:3,3]=vec(e.attrib['xyz'])
    return T
joints=[tree.find(f'joint[@name="joint{i}"]') for i in range(1,9)]
if any(j is None for j in joints):
    raise ValueError("Expected PiPER V100 joints joint1 through joint8")
for index, joint in enumerate(joints):
    parent = "arm_base" if index == 0 else "link" + str(min(index,6))
    if (joint.find("parent").get("link") != parent or
            joint.find("child").get("link") != f"link{index+1}" or
            joint.get("type") != ("revolute" if index < 6 else "prismatic") or
            (index < 6 and not np.allclose(vec(joint.find("axis").get("xyz")),[0,0,1]))):
        raise ValueError("This recipe assumes the V100 joint topology, axes and orientation")
pre=[origin(j.find('origin')) for j in joints]
ax=[vec(j.find('axis').get('xyz')) for j in joints]
limits=np.array([[float(j.find('limit').get(k)) for j in joints] for k in ['lower','upper','velocity']])
parents=[0,1,2,3,4,5,6,6]
def fk(q):
    Ts=[np.eye(4)]
    for i,j in enumerate(q):
        link=Ts[parents[i]]@pre[i]
        if i<6:
            c,s=np.cos(j),np.sin(j)
            link[:3,:3]=link[:3,:3]@np.array([[c,-s,0],[s,c,0],[0,0,1]])
        else:link[:3,3]+=link[:3,:3]@ax[i]*j
        Ts.append(link)
    return np.array(Ts)
def read_link(k):
    link=tree.find('link[@name="%s"]'%('arm_base' if not k else f'link{k}'))
    vis=link.find('visual')
    model=A/Path(vis.find('geometry/mesh').get('filename')).name
    frame=origin(vis.find('origin'))
    doc=ET.fromstring(model.read_text(encoding='utf8').replace('xmlns="http://www.collada.org/2005/11/COLLADASchema"',''))
    assert doc.find('.//up_axis').text=='Z_UP'
    effects={e.get('id'):vec(e.find('.//diffuse/color').text)[:3] for e in doc.findall('.//effect')}
    materials={m.get('id'):effects[m.find('instance_effect').get('url')[1:]] for m in doc.findall('.//library_materials/material')}
    data={g.get('id'):g.find('mesh') for g in doc.findall('.//library_geometries/geometry')}
    for node in doc.findall('.//node'):
        it=node.find('instance_geometry')
        if it is None:continue
        T=frame@vec(node.find('matrix').text).reshape(4,4)
        assigns={e.get('symbol'):materials[e.get('target')[1:]] for e in node.findall('.//instance_material')}
        mesh=data[it.get('url')[1:]]
        src={e.get('id'):vec(e.find('float_array').text).reshape(-1,3) for e in mesh.findall('source') if e.find('technique_common/accessor').get('stride')=='3'}
        for v in mesh.findall('vertices'):src[v.get('id')]=src[v.find('input').get('source')[1:]]
        for tri in mesh.findall('triangles'):
            color=assigns[tri.get('material')]
            ins=tri.findall('input')
            stride=max(int(w.get('offset')) for w in ins)+1
            idx=np.fromstring(tri.find('p').text,sep=' ',dtype=int).reshape(-1,stride)
            def get(name):
                w=next(w for w in ins if w.get('semantic')==name)
                return src[w.get('source')[1:]][idx[:,int(w.get('offset'))]]
            pts=get('VERTEX')@T[:3,:3].T+T[:3,3]
            norms=get('NORMAL')@np.linalg.inv(T[:3,:3])
            norms/=np.maximum(1e-12,np.linalg.norm(norms,axis=1,keepdims=True))
            x,ids=np.unique(np.c_[pts,norms].astype('f'),axis=0,return_inverse=True)
            if len(ids)<=3:continue # stray single-triangle DAE helper
            yield x,ids.reshape(-1,3).astype('i'),color
@lru_cache(1)
def parts():
    return [list(read_link(i)) for i in range(9)]
def allverts(i):
    return np.vstack([g[0][:,:3] for g in parts()[i]])
HOME=np.array([0,2.1,-.85,0,-1.15,0.])
ALIGN=np.array([[0.,0.,1.],[1.,0.,0.],[0.,1.,0.]])
SIM=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
TCP=.135
GAP=.033
def inverse(q,xyz,rot):
    q=q.copy()
    for step in range(16):
        T=fk(q); R=T[6,:3,:3]
        p=T[6,:3,3]+TCP*R[:,2]
        err=np.r_[xyz-p,Rotation.from_matrix(rot@R.T).as_rotvec()]
        if err@err<1e-20: return q
        axes=T[1:,:3,2]
        J=np.vstack((np.cross(axes,p-T[1:,:3,3]).T,axes.T))
        q+=np.linalg.solve(J,err)
    raise ValueError(('unreachable pose',xyz,rot,q))
