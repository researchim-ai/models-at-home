"""Documented research exports and upstream reference/browser schemas, parsed as data."""
import json
import math
from pathlib import Path


def bounded_json(path):
    if path.is_symlink() or path.stat().st_size>8_000_000:
        raise ValueError('Research JSON must be a regular file of at most 8 MB')
    return json.loads(path.read_text(encoding='utf-8'))


def read_export(path, budget):
    from .trace_import import file_rows
    path=Path(path).expanduser()
    if path.is_symlink():raise ValueError('Symlink exports are not supported')
    if path.is_dir():
        all_files=list(path.rglob('*'))
        if any(p.is_symlink() for p in all_files):raise ValueError('Research export contains a symlink')
        if sum(p.stat().st_size for p in all_files if p.is_file())>budget:
            raise ValueError('Research artifacts exceed the export budget')
        histories=sorted(path.rglob('history.json'))
        if histories:
            if len(histories)>1000:raise ValueError('At most 1,000 browser task histories per import')
            for history in histories:
                result=history.with_name('result.json')
                if not result.is_file():raise ValueError('Browser history needs its sibling result.json with instruction/evaluator outcome')
                row=bounded_json(result)
                if not isinstance(row,dict):raise ValueError('Browser result.json must be an object')
                row['_browser_history']=bounded_json(history)
                row['_trace_dir']=str(history.parent.resolve())
                row['_export_root']=str(path.resolve())
                yield row
            return
        files=sorted(path.rglob('*.jsonl')) or sorted(path.rglob('*.json'))
        if not files or len(files)>1000:raise ValueError('Choose an export containing 1..1000 JSON/JSONL files')
    else:files=[path]
    total=0
    for file in files:
        total+=file.stat().st_size
        if total>budget:raise ValueError('Research exports exceed the byte budget')
        for row in file_rows(file,'auto',budget):
            if not isinstance(row,dict):raise ValueError('Research export rows must be JSON objects')
            yield {**row,'_trace_dir':str(file.parent.resolve()),'_export_root':str((path if path.is_dir() else path.parent).resolve())}


def image_path(row, value):
    path=Path(value).expanduser()
    if not path.is_absolute():path=Path(row['_trace_dir'])/path
    root=Path(row['_export_root']).resolve()
    if path.is_symlink() or not path.resolve().is_relative_to(root) or not path.is_file():
        raise ValueError('Research screenshot must be an existing file inside the export directory')
    return str(path.resolve())


def metadata(row, c):
    supplied=row.get('environment_metadata') or {}
    if not isinstance(supplied,dict):raise ValueError('environment_metadata must be an object')
    reward=supplied.get('reward',row.get('total_reward',row.get('reward')))
    if reward is None and type(row.get('passed')) is bool:reward=float(row['passed'])
    if reward is not None and (not isinstance(reward,(int,float)) or not math.isfinite(float(reward))):
        raise ValueError('Research evaluator reward must be a finite number or null')
    for key in ('terminated','truncated'):
        value=supplied.get(key,row.get(key))
        if value is not None and type(value) is not bool:raise ValueError(key+' must be boolean or null')
    return {**supplied,'provider':c.get('environment_profile','research'),'reward':reward,
            'terminated':supplied.get('terminated',row.get('terminated',row.get('is_done'))),
            'truncated':supplied.get('truncated',row.get('truncated')),
            'source_split':supplied.get('source_split',row.get('split','unspecified')),
            'verification_scope':supplied.get('verification_scope','upstream_episode_outcome'),
            'per_response_verified':False}


def convert(row, c):
    from .agent_data import conversation, pair
    from .research_rollouts import example, dump
    meta=metadata(row,c)
    result=[]
    if '_browser_history' in row:
        history=row['_browser_history']
        steps=history if isinstance(history,list) else history.get('history')
        if not isinstance(steps,list) or not row.get('instruction'):
            raise ValueError('Expected browser history list and task instruction')
        folder=Path(row['_trace_dir']);visual=c.get('target')=='vlm'
        # Upstream may skip failed API turns without recording a step index. Never silently mispair images/actions.
        if visual and len(list((folder/'screenshots').glob('step_*.png')))!=len(steps):
            raise ValueError('Browser screenshot/history counts differ; export explicit per-step image paths instead')
        messages=[{'role':'user','content':row['instruction']}]
        for index,step in enumerate(steps):
            if not isinstance(step,dict) or not isinstance(step.get('actions'),list):
                raise ValueError('This browser history version needs an upstream messages/steps export; native browser-use index actions are not converted to coordinate actions')
            response=dump({'actions':step['actions'],'thought':step.get('thought','')})
            image=image_path(row,'screenshots/step_'+str(index)+'.png') if visual else None
            result.append(example(messages,response,image))
            messages.extend([{'role':'assistant','content':response},{'role':'user','content':'Next browser observation.'}])
    elif isinstance(row.get('tool_chain'),list) and 'question' in row and 'final_answer' in row:
        messages=[{'role':'user','content':dump(row['question'])}]
        for step in row['tool_chain']:
            if not isinstance(step,dict) or not step.get('tool') or 'observation' not in step:
                raise ValueError('Expected an executed Agent-World tool chain')
            messages.extend([{'role':'assistant','content':dump({'name':step['tool'],'arguments':step.get('arguments',{})})},
                             {'role':'tool','content':dump(step['observation'])}])
        messages.append({'role':'assistant','content':dump(row['final_answer'])})
        result=conversation(messages,trace_mode=c.get('trace_mode','preserve'))
        meta.update(verification_scope='upstream_reference_chain_replay',reward=None,source_split='generated_reference',rubrics=row.get('rubrics'),environment_id=row.get('env_id'),environment_name=row.get('env_name'),taxonomy=row.get('taxonomy'))
    elif isinstance(row.get('messages'),list) and c.get('target')!='vlm':
        if c.get('target')=='vlm':
            raise ValueError('Visual research exports need explicit observation/action/image steps, not an episode-level messages list')
        result=conversation(row['messages'],row.get('tools'),c.get('trace_mode','preserve'))
    elif isinstance(row.get('steps'),list) and row.get('instruction'):
        messages=[{'role':'user','content':row['instruction']}]
        for step in row['steps']:
            if not isinstance(step,dict) or 'observation' not in step or 'action' not in step:
                raise ValueError('Each research step needs observation and action')
            if len(messages)==1:messages[0]['content']+='\n'+dump(step['observation'])
            else:messages.append({'role':'user','content':dump(step['observation'])})
            image=image_path(row,step['image']) if c.get('target')=='vlm' and step.get('image') else None
            if c.get('target')=='vlm' and image is None:raise ValueError('Each visual step needs its pre-action image')
            response=dump(step['action']);result.append(example(messages,response,image))
            messages.append({'role':'assistant','content':response})
    else:
        raise ValueError('Unsupported research export: use messages, explicit observation/action steps, or supported upstream browser/reference output')
    if not result:raise ValueError('Research trace has no trainable actions')
    for item in result:
        item['environment_metadata']=meta
        item['trace_metadata']={'format':'research','provider':meta['provider'],'per_response_verified':False}
    return result
