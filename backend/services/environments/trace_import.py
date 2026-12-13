"""Explicit text trace formats. Files are parsed as JSON, never pickle or executable code."""
import json
from pathlib import Path


def file_rows(path,format,budget):
    if format=='research':
        from .research_import import read_export
        yield from read_export(path,budget)
        return
    path=Path(path).expanduser()
    if format=='harbor' and path.is_dir():
        files=sorted(path.glob('**/trajectory.json'))
        if not files or len(files)>1000:raise ValueError('Choose a Harbor directory with 1..1000 trajectory.json files')
    else:files=[path]
    total=0
    for file in files:
        if file.is_symlink():raise ValueError('Symlink trace files are not supported')
        total+=file.stat().st_size
        if total>budget:raise ValueError('Selected trace files exceed the export budget')
        if file.suffix.lower()=='.json':
            if file.stat().st_size>8_000_000:raise ValueError('JSON trace exceeds 8 MB; export JSONL or smaller task files')
            value=json.loads(file.read_text(encoding='utf-8'))
            if isinstance(value,dict) and isinstance(value.get('simulations'),list):value=value['simulations']
            for row in value if isinstance(value,list) else [value]:
                if not isinstance(row,dict):raise ValueError('Each trace must be a JSON object')
                yield row
        elif file.suffix.lower()=='.jsonl':
            with file.open(encoding='utf-8') as handle:
                while True:
                    line=handle.readline(8_000_001)
                    if not line:break
                    if len(line)>8_000_000:raise ValueError('Trace line exceeds 8 MB')
                    if line.strip():yield json.loads(line)
        else:raise ValueError('Choose JSON, JSONL, or a Harbor trajectory directory')


def convert(row,format,c):
    from .agent_data import conversation,normalize
    if format=='research':
        from .research_import import convert as research_convert
        return research_convert(row,c)
    if format=='adp' or (format=='auto' and 'conversations' in row and 'system' in row):return normalize(row,'adp',c)
    if format=='harbor' or (format=='auto' and 'steps' in row and ('schema_version' in row or 'agent' in row)):
        steps=row.get('steps')
        if not isinstance(steps,list):raise ValueError('Expected ATIF v1 steps list; ATIF v2 event streams are not supported')
        messages=[]
        for step in steps:
            source=step.get('source');role={'agent':'assistant','user':'user','system':'system'}.get(source)
            if role is None:raise ValueError('Unsupported ATIF step source')
            message={'role':role,'content':step.get('message','')}
            if step.get('reasoning_content'):message['reasoning_content']=step['reasoning_content']
            if step.get('tool_calls'):message['tool_calls']=step['tool_calls']
            messages.append(message)
            observation=step.get('observation') or {}
            for result in observation.get('results',[]):
                messages.append({'role':'tool','content':result.get('content'),'tool_call_id':result.get('source_call_id')})
        result=conversation(messages,row.get('tools'),c.get('trace_mode','preserve'))
        for item in result:item['trace_metadata']={'format':'ATIF v1','session_id':row.get('session_id'),'agent':row.get('agent'),'per_response_verified':False}
        return result
    if format=='verifiers':
        prompt,completion=row.get('prompt'),row.get('completion')
        if not isinstance(prompt,list) or not isinstance(completion,list):raise ValueError('Use Verifiers prompt/completion conversation JSONL export; native v1 trace graphs need upstream SFT export')
        result=conversation(prompt+completion,row.get('tools'),c.get('trace_mode','preserve'))
        for item in result:item['trace_metadata']={'format':'Verifiers prompt/completion','reward':row.get('reward'),'per_response_verified':False}
        return result
    if format in ('tau2','messages'):
        messages=row.get('messages')
        if not isinstance(messages,list):raise ValueError('Expected exported messages list')
        result=conversation(messages,row.get('tools'),c.get('trace_mode','preserve'))
        for item in result:item['trace_metadata']={'format':format,'task_id':row.get('task_id'),'reward':row.get('reward_info',row.get('reward')),'per_response_verified':False}
        return result
    if format=='auto':
        if isinstance(row.get('prompt'),list) and isinstance(row.get('completion'),list):return convert(row,'verifiers',c)
        if 'conversations' in row:return conversation(row['conversations'],row.get('tools'),c.get('trace_mode','preserve'))
        messages=row.get(c.get('messages_field','messages'))
        if isinstance(messages,(list,str)):return conversation(messages,row.get('tools'),c.get('trace_mode','preserve'))
    return None
