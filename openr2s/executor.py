"""Run a JSON graph of selected operations. Only the host supplies file handles."""
import json,re,hashlib,subprocess
from pathlib import Path
from .native import call,OPS
from .io import save,read,sha256_file
LINKS={'mass_result':'mass_anchor','friction_result':'friction_anchor','asset':'asset_anchor',
       'prediction':'prediction_anchor','folder':'anchor'}
DIRECT={'box_build','box_rollout','box_score','semantic_build','response_rank','semantic_prepare'}
PATHS={'video','mass_result','friction_result'}
ID=re.compile('[A-Za-z][A-Za-z0-9_]{0,63}')
class Artifact(str):
    pass

def refs(x):
    if isinstance(x,dict):
        if '$ref' in x:
            yield str(x['$ref']).split('/',1)[0]
        for v in x.values():
            yield from refs(v)
    if isinstance(x,list):
        for v in x:
            yield from refs(v)

def resolve(x,outputs,assets):
    if isinstance(x,list):
        return [resolve(e,outputs,assets) for e in x]
    if not isinstance(x,dict):
        return x
    if set(x)=={'$data'}:
        if x['$data'] not in assets:
            raise ValueError('missing registered data '+str(x['$data']))
        return assets[x['$data']]
    if set(x)=={'$ref'}:
        k,*parts=x['$ref'].split('/')
        v=outputs[k]
        for p in parts:
            v=v[int(p)] if isinstance(v,list) else v[p]
        if isinstance(v,Artifact) and v.endswith('.npy'):
            return {'npy':v}
        return v
    if any(k.startswith('$') for k in x):
        raise ValueError('expected a single $ref or $data')
    return {k:resolve(v,outputs,assets) for k,v in x.items()}

def check_paths(x):
    if isinstance(x,dict):
        if 'npy' in x and not isinstance(x['npy'],Artifact):
            raise ValueError('NPY must come from registered data or a prior tool')
        for v in x.values():
            check_paths(v)
    if isinstance(x,list):
        for v in x:
            check_paths(v)
    if isinstance(x,Artifact) and not Path(x).exists():
        raise ValueError('registered artifact missing')

def native_step(node,folder,outputs,assets,defaults):
    op=node["op"]
    spec=OPS[op]
    inputs=dict(node.get('inputs',{}))
    if op in defaults and node.get('auto',True):
        base=defaults[op]
        inputs={**(base(folder) if callable(base) else base),**inputs}
    req={k:v for k,v in spec['input']['required'].items() if k!='dest'}
    for key,anchor in LINKS.items():
        ref=inputs.get(key)
        if anchor in req and isinstance(ref,dict) and str(ref.get('$ref','')).endswith('/dest'):
            inputs.setdefault(anchor,{'$ref':ref['$ref'][:-4]+'anchor'})
    missing={k:v for k,v in req.items() if inputs.get(k) is None}
    if missing:
        return dict(state='missing_inputs',missing=missing,units=spec['units'],requires=spec['preconditions'])
    if 'dest' in inputs:
        raise ValueError('destination is allocated by controller')
    data=resolve(inputs,outputs,assets)
    check_paths(data)
    dest=folder/('score.json' if op=='box_score' else 'output')
    if op in DIRECT:
        args={}
        for key in set(spec['args'])-{'dest'}:
            value=data[key]
            if key in ('spec','reference','control') and isinstance(value,dict):
                save(folder/(key+'.json'),value)
                value=Artifact(folder/(key+'.json'))
            if key not in LINKS.values() and not isinstance(value,Artifact):
                raise ValueError(key+' requires registered artifact or upstream output')
            args[key]=value
        if set(data)-set(args):
            raise ValueError('unknown arguments '+str(set(data)-set(args)))
        if op=='semantic_prepare' and read(Path(args['source'])).get('network') is not False:
            raise ValueError('use a registered offline training manifest')
        if op=='semantic_build':
            plan=read(Path(args['folder'])/'plan.json')
            if plan.get('status')!='candidate':
                return dict(state='needs_evidence',reason=plan.get('reason','no candidate scenario'))
    else:
        for key in PATHS.intersection(data):
            if not isinstance(data[key],Artifact):
                raise ValueError(key+' needs a registered artifact')
        save(folder/'input.json',data)
        args={'source':str(folder/'input.json')}
    job=folder/'job.json'
    save(job,dict(schema='r2s/1',op=op,args=dict(args,dest=str(dest))))
    receipt=call(job)
    save(folder/'receipt.json',receipt)
    if receipt.get('status')!='ok':
        return dict(state='invalid_input',reason=receipt.get('reason',str(receipt))[:600],requires=spec['preconditions'])
    canonical=json.dumps(read(job),sort_keys=True,ensure_ascii=False,indent=2,allow_nan=False).encode()
    if receipt['op']!=op or receipt['request_sha256']!=hashlib.sha256(canonical).hexdigest() or not dest.exists():
        raise ValueError('receipt or destination mismatch')
    result=dict(receipt['result'],dest=Artifact(dest))
    files={}
    for name,path in result.get('files',{}).items():
        path=Path(path).resolve(strict=True)
        if not path.is_relative_to(dest.resolve()):
            raise ValueError('unexpected output file')
        files[name]=Artifact(path)
    if dest.is_dir():
        for path in dest.iterdir():
            if path.suffix in ('.npy','.json') and path.is_file() and not path.is_symlink():
                files[path.name]=Artifact(path)
    result['files']=files
    if 'anchor' in result and (dest/'lock.json').is_file() and sha256_file(dest/'lock.json')!=result['anchor']:
        raise ValueError('output seal mismatch')
    status=result.get('status')
    if not status and isinstance(result.get('fit'),dict):
        status=result['fit'].get('status')
    state='executed'
    if status in ('rejected','reject','needs_evidence','insufficient','ambiguous','fail','unknown'):
        state='needs_evidence' if status=='needs_evidence' else 'rejected'
    return dict(state=state,value=result,receipt=sha256_file(folder/'receipt.json'))

def run(plan,root,assets=None,defaults=None,*,registry=None,score_assets=None):
    from .registry import build
    if registry is None: registry=build()
    if not isinstance(plan,list) or len(plan)>100:
        raise ValueError('expected a list of at most 100 steps')
    root.mkdir(parents=True,exist_ok=False)
    pending={}
    for node in plan:
        key=node['id']
        if not ID.fullmatch(key) or key in pending:
            raise ValueError('invalid or duplicate step id')
        pending[key]=node
    save(root/'plan.json',plan)
    outputs={}
    results={}
    while pending:
        modeling=score_assets is not None and any(n.get("stage")!="score" for n in pending.values())
        ready=[k for k,n in pending.items() if (not modeling or n.get("stage")!="score") and not set(refs(n.get('inputs',{}))).intersection(pending)]
        if not ready:
            for k,n in pending.items():
                results[k]=dict(op=n['op'],state='blocked',reason='cyclic dependency',dependencies=sorted(set(refs(n))))
            break
        for k in ready:
            node=pending.pop(k)
            folder=root/k
            folder.mkdir()
            blocked=sorted(set(refs(node))-outputs.keys())
            if blocked:
                info=dict(state='blocked',dependencies=blocked,reason='upstream missing or rejected')
            elif node['op'] not in registry:
                info=dict(state='unknown_tool')
            else:
                try:
                    handles=assets or {}
                    if node.get("stage")=="score" and score_assets is not None:
                        handles={**handles,**score_assets}
                    info=registry[node["op"]].invoke(node,folder,outputs,handles,defaults or {})
                except (ValueError,KeyError,TypeError,RuntimeError,IndexError,OSError,subprocess.SubprocessError) as exc:
                    if str(exc).startswith('missing registered data '):
                        info=dict(state='missing_inputs',missing=[str(exc)])
                    else:info=dict(state='error',reason=str(exc)[:600])
            results[k]=dict(op=node['op'],**info)
            if info['state']=='executed':
                outputs[k]=info['value']
            save(folder/'status.json',results[k])
            print(k,node['op'],info['state'],flush=True)
    save(root/'results.json',results)
    return results
