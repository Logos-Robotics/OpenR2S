"""Evaluate an explicit Agent proposal against a sealed Deform360 interactions study."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import numpy as np
from .io import read,save,verify,seal,sha256_file
from .interaction_study import checked_graph
from .engines import GPU_DRIVES

def digest():
    src=Path(__file__).parent
    files=[src/f for f in ('physical_scene.py','gpu_study.py','coverage.py','engines.py')]
    files+=sorted((src/'backends').glob('*.py'))
    return {f.name:sha256_file(f) for f in files}

def validate(cfg):
    if set(cfg)!={'candidates','weights'} or not cfg['candidates'] or len(cfg['candidates'])>8:
        raise ValueError('Expected 1..8 proposed GPU configurations')
    for tag,c in cfg['candidates'].items():
        if not tag.isascii() or not tag.isalnum() or not tag[0].isalpha() or len(tag)>22 or c['engine'] not in GPU_DRIVES or c['device'] not in ['2','3']:
            raise ValueError('Invalid engine, candidate or device')
        if set(c)-{'engine','device','params','per_object'}:raise ValueError('Unknown field')
        for params in [c.get('params',{}),*c.get('per_object',{}).values()]:
            if not isinstance(params,dict) or any(not isinstance(v,(str,int,float)) for v in params.values()) or set(params)&{'device','scene','route','task'}:
                raise ValueError('Use scalar model parameters')
    if not isinstance(cfg['weights'],list) or len(cfg['weights'])>5 or any(type(w) not in (float,int) or not 0<w<1 for w in cfg['weights']):
        raise ValueError('Invalid blend grid')
    if cfg['candidates'].get('parent',{}).get('engine')!='rsi':
        raise ValueError('Require explicit parent control')

def choose(A,B):
    if not A or not B or any(set(x)!=set(A[0]) for x in A+B):raise ValueError('Incomplete comparison')
    means=lambda rows:{k:float(np.mean([r[k] for r in rows])) for k in rows[0]}
    a,b=means(A),means(B)
    if not all(np.isfinite(v) and v>=0 for v in [*a.values(),*b.values()]):raise ValueError('Invalid score')
    eligible=[k for k in a if a[k]<=a['parent'] and b[k]<b['parent']*.99 and all(r[k]<=1.10*r['parent'] for r in B)]
    return dict(A=a,B1=b,selected=min(eligible,key=lambda k:(b[k],k)) if eligible else 'parent')

def run(root,cfg,out):
    validate(cfg)
    verify(root)
    out.mkdir(parents=True,exist_ok=False)
    src=root/'study'
    cpu=read(src/'fit.json')['shortlist']
    inventory=read(src/'inventory.json')
    jobs=cfg['candidates']
    save(out/'proposal.json',cfg)
    pre=dict(source=sha256_file(root/'manifest.json'),code=digest(),proposal=sha256_file(out/'proposal.json'),cpu=cpu)
    save(out/'start.json',pre)
    plan=[dict(id='route',op='sim_route',inputs=dict(needs=['driven_solid','driven_strand']))]
    routes=checked_graph(out/'routing',plan)['route']['value']['metrics']
    route=out/'routing/route/output'
    def solve(device,events):
        for obj,e,split in events:
            task='driven_'+inventory[obj][str(e)]['body']
            scene=root/'inputs'/obj/str(e)
            for tag,spec in jobs.items():
                if spec['device']!=device:continue
                op='sim_'+spec['engine']
                if not any(s['op']==op and s['detected'] and not s['missing'] and device in s['devices'] for s in routes[task]['solvers']):
                    raise ValueError('Missing backend '+op)
                params={**spec.get('params',{}),**spec.get('per_object',{}).get(obj,{})}
                node=dict(id="solve",op=op,inputs=dict(task=task,device=device,scene={"$data":"scene"},route={"$data":"route"},**params))
                print('RUN',device,obj,e,tag,flush=True)
                checked_graph(out/split/obj/str(e)/tag,[node],dict(scene=scene,route=route))
    def score(obj,e,split):
        case=out/split/obj/str(e)
        prior=src/split/obj/str(e)
        paths={name:case/name/'solve/output' for name in jobs}
        for i,tag in enumerate(cpu[obj]):
            paths['cpu'+str(i)]=prior/tag/'simulation/solve/output'
        allruns={k:{"$data":k} for k in paths}
        steps=[]
        for k in list(paths):
            if k=='parent':continue
            for i,w in enumerate(cfg['weights']):
                name='mix'+str(i)+'x'+k
                if name in allruns:raise ValueError('Tag collision')
                steps.append(dict(id=name,op='sim_blend',inputs=dict(runs=[allruns['parent'],allruns[k]],weights=[1-w,w])))
                allruns[name]={"$ref":name+"/dest"}
        for k,v in allruns.items():
            steps.append(dict(id='eval'+k,op='sim_score',inputs=dict(metric='material_points',runs=[v],observations={"$data":"target"})))
        r=checked_graph(case/'analysis',steps,{**paths,"target":prior/'observations.npz'})
        return {k:r['eval'+k]['value']['metrics']['scores'][0]['epe_mm'] for k in allruns}
    def stage(episodes):
        events=[]
        for obj in inventory:
            for e in episodes:
                meta=inventory[obj][str(e)]
                split='A' if e<5 else 'B1' if e<7 else 'B2'
                if meta["event"]!=obj+'/'+str(e) or meta["split"]!=split:raise ValueError('Invalid event')
                if meta['qc']!='ok':
                    if split=='B2':raise ValueError('Missing test case')
                    continue
                events.append((obj,e,split))
        with ThreadPoolExecutor(2) as workers:
            fs=[workers.submit(solve,d,events) for d in sorted({s['device'] for s in jobs.values()})]
            for f in fs:f.result()
        rows={}
        for obj,e,split in events:
            rows.setdefault(obj,{})[str(e)]=score(obj,e,split)
        return rows
    dev=stage(range(7))
    save(out/'development.json',dev)
    picks={o:choose([v for i,v in rows.items() if int(i)<5],[v for i,v in rows.items() if int(i)>=5]) for o,rows in dev.items()}
    lock=dict(**pre,choices=picks,development=sha256_file(out/'development.json'),route=sha256_file(route/'manifest.json'))
    if digest()!=pre['code']:raise ValueError('Implementation changed')
    save(out/'frozen.json',lock)
    token=sha256_file(out/'frozen.json')
    print('FROZEN',{o:v['selected'] for o,v in picks.items()},flush=True)
    tests=stage(range(7,10))
    verify(root)
    if digest()!=pre["code"] or sha256_file(out/'frozen.json')!=token or sha256_file(out/'proposal.json')!=pre['proposal']:
        raise ValueError("Study changed")
    summary={}
    for obj,rows in tests.items():
        tag=picks[obj]['selected']
        mean={k:float(np.mean([v[k] for v in rows.values()])) for k in rows['7']}
        summary[obj]=dict(selected=tag,test_mm=mean[tag],parent_mm=mean['parent'],controls_mm=mean)
    macro={k:float(np.mean([v[k] for v in summary.values()])) for k in ('parent_mm','test_mm')}
    save(out/'test.json',tests)
    save(out/'report.json',dict(frozen=token,objects=summary,macro=macro))
    seal(out)
    print('FINISHED',macro,flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("prior","proposal","out"):parser.add_argument(k,type=Path)
    a=parser.parse_args()
    run(a.prior.resolve(),read(a.proposal),a.out.resolve())
