"""Build a new version of an asset. Rigid and unresolved cases stay out of FEM."""
import argparse,subprocess,os,shutil
from pathlib import Path
from ego2sim.io import digest,load,write
from .mesh import validate,build

def create(spec,dest,route=None,blend=None,object_name='SoftBody',resolution=1.,fixture=False):
    spec,dest=Path(spec),Path(dest)
    a=load(spec)
    validate(a)
    if fixture==bool(route):raise ValueError('supply a material decision or explicitly choose a fixture')
    if route:
        entry=load(route)
        label=entry.get('material',entry.get('result',entry)).get('label')
        if label!='deformable':raise ValueError('FEM requires a deformable decision')
        if entry.get('id',a['id'])!=a['id'] or entry.get('state',a['state'])!=a['state']:raise ValueError('scope')
    if not .4<=resolution<=2 or max(a['size_m'])/a['mesh_pitch_m']*resolution>90:raise ValueError('resolution')
    if dest.exists():raise FileExistsError(dest)
    cmd=['blender','-b','--factory-startup','--disable-autoexec','-t','1']
    if blend:cmd.append(str(Path(blend).resolve()))
    cmd+=['--python-exit-code','3','-P',str(Path(__file__).with_name('author.py')),'--',str(spec.resolve()),str(dest.resolve())]
    cmd+=['external',object_name] if blend else [str(resolution)]
    # Keep machine-readable CLI output free of native Blender messages.
    subprocess.run(cmd,check=True,stdout=2,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''))
    if blend:shutil.copyfile(blend,dest/'source.blend')
    build(dest)
    write(dest/'provenance.json',dict(source=digest(dest/'source.blend'),mesh=digest(dest/'mesh.json'),spec=digest(spec),
          material=digest(route) if route else 'synthetic bench',resolution=resolution))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('spec',type=Path);p.add_argument('dest',type=Path)
    p.add_argument('--route',type=Path);p.add_argument('--fixture',action='store_true')
    p.add_argument('--blend',type=Path);p.add_argument('--object-name',default='SoftBody')
    p.add_argument('--resolution',type=float,default=1.)
    create(**vars(p.parse_args()))
