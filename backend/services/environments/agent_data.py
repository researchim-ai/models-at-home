"""Bounded dataset acquisition/generation and schema-checked portable SFT export."""
import hashlib
import io
import json
import math
from pathlib import Path
import random
import re
from itertools import islice
from contextlib import contextmanager
import shutil
from PIL import Image
from backend.paths import atomic_json
from .data_catalog import dataset


@contextmanager
def opened_rows(rows):
    iterator=iter(rows)
    try:yield iterator
    finally:
        close=getattr(iterator,'close',None)
        if callable(close):close()


def field(row,path):
    value=row
    for key in path.split('.'):
        try:value=value[int(key)] if isinstance(value,list) else value[key]
        except (KeyError,IndexError,TypeError,ValueError):return None
    return value


def text(value):
    if isinstance(value,str):return value
    if value is None:return ''
    if isinstance(value,(dict,list)):return json.dumps(value,ensure_ascii=False,allow_nan=False)
    return str(value)


def trace_text(content,reasoning=None,mode='preserve'):
    content=text(content)
    if mode=='answer_only':
        return re.sub(r'^\s*<think>.*?</think>\s*','',content,count=1,flags=re.S)
    reasoning=text(reasoning)
    if reasoning.strip() and reasoning not in content:return '<think>\n'+reasoning+'\n</think>\n'+content
    return content


def conversation(messages,tools=None,trace_mode='preserve'):
    if isinstance(messages,str):messages=json.loads(messages)
    if not isinstance(messages,list) or not messages:raise ValueError('Expected a nonempty messages/conversations list')
    context=[];result=[]
    if tools:context.append('Available tools (JSON):\n'+text(tools))
    for item in messages:
        if isinstance(item,str):item=json.loads(item)
        if not isinstance(item,dict):raise ValueError('Each conversation message must be an object')
        role=item.get('role',item.get('from',''))
        role={'human':'user','gpt':'assistant','function_call':'assistant','function':'tool','observation':'tool'}.get(role,role)
        if role not in ('system','user','assistant','tool'):raise ValueError('Unknown conversation role: '+str(role))
        content=text(item.get('content',item.get('value')))
        if role=='assistant':content=trace_text(content,item.get('reasoning_content',item.get('reasoning')),trace_mode)
        extra={key:item[key] for key in ('tool_calls','function_call','name','tool_call_id') if item.get(key) is not None}
        if extra:content+='\n'+text(extra)
        if role=='assistant' and content.strip() and context:
            prompt='\n\n'.join(context)
            result.append({'messages':[{'role':'user','content':prompt},{'role':'assistant','content':content}], 'prompt':prompt,'response':content})
        if content.strip():context.append(role.upper()+': '+content)
    if not result:raise ValueError('No assistant targets found')
    return result


def pair(prompt,response,trace_mode='preserve'):
    prompt,response=text(prompt),trace_text(response,mode=trace_mode)
    if not prompt.strip() or not response.strip():raise ValueError('Nonempty prompt and response are required')
    return {'messages':[{'role':'user','content':prompt},{'role':'assistant','content':response}],'prompt':prompt,'response':response}


def normalize(row,schema,c):
    if not isinstance(row,dict):raise ValueError('Dataset row must be an object')
    mode=c.get('trace_mode','preserve')
    if schema=='custom' and c.get('mode')=='import':
        from .trace_import import convert
        converted=convert(row,c.get('import_format','auto'),c)
        if converted is not None:
            if c.get('target')=='vlm':
                for item in converted:
                    if '_image' not in item:item['_image']=field(row,c['image_field'])
            return converted
    if schema=='rl_tasks':
        from .rl_tasks import normalize as normalize_rl
        return normalize_rl(row,c)
    if schema in ('terminal_trace','terminal_pivot'):
        from .terminal_data import normalize as terminal_normalize
        return terminal_normalize(row,schema,c)
    if schema=='mimo_tasks':
        messages=row.get('prompt')
        if not isinstance(messages,list) or not messages or any(not isinstance(message,dict) or message.get('role') not in ('system','user') or not isinstance(message.get('content'),str) for message in messages):raise ValueError('Expected MiMo task prompt messages, without assistant completions')
        prompt='\n\n'.join(message['role'].upper()+': '+message['content'] for message in messages)
        if not prompt.strip():raise ValueError('MiMo task prompt is empty')
        extra=row.get('extra_info') or {};reward=row.get('reward_model')
        if not isinstance(extra,dict) or not isinstance(reward,dict):raise ValueError('Expected MiMo extra_info and reward_model objects')
        instance=extra.get('instance_json')
        if isinstance(instance,str):instance=json.loads(instance)
        if instance is None:instance={}
        if not isinstance(instance,dict):raise ValueError('Expected MiMo instance JSON object')
        domain=(c.get('_source') or {}).get('subset',c.get('dataset_id','mimo'))
        identifier=extra.get('instance_id',extra.get('src_id',instance.get('instance_id')))
        identifier=str(identifier) if identifier is not None else hashlib.sha256(prompt.encode()).hexdigest()
        metadata={'collection':'XiaomiMiMo/MiMo-V2.6-RL-oss','domain':domain,'instance_id':identifier,'docker_image':instance.get('docker_image'),'reward_style':reward.get('style'),'assets_downloaded':False,'runtime_connected':False,'completion_available':False}
        return [{'prompt':prompt,'messages':messages,'task_id':'MiMo:'+domain+':'+identifier,'task_spec':row,'task_metadata':metadata}]
    if schema=='swe_openhands':
        result=conversation(row.get('trajectory'),row.get('tools',c.get('_source_tools')),mode)
        for item in result:item['trace_metadata']={'teacher':'Qwen3-Coder-480B-A35B-Instruct','instance_id':row.get('instance_id'),'trajectory_id':row.get('trajectory_id'),'repo':row.get('repo'),'repo_license':row.get('license'),'source_dataset':row.get('dataset'),'per_response_verified':False}
        return result
    if schema=='openresearcher':
        messages=[]
        for original in row.get('messages',[]):
            if not isinstance(original,dict):raise ValueError('Expected OpenResearcher message objects')
            content=original.get('content');parts=[]
            if isinstance(content,list):
                for block in content:
                    if not isinstance(block,dict):raise ValueError('Expected structured content blocks')
                    if isinstance(block.get('text'),str):parts.append(block['text'])
                    metadata={key:value for key,value in block.items() if value is not None and key not in ('type','text')}
                    if metadata:parts.append(text(metadata))
                content='\n'.join(parts)
            else:content=text(content)
            role=original.get('role');message={'role':'system' if role=='developer' else role,'content':('DEVELOPER instruction:\n' if role=='developer' else '')+content}
            if role=='assistant' and original.get('recipient'):
                arguments=content
                try:arguments=json.loads(content)
                except ValueError:pass
                message['content']='';message['tool_calls']=[{'type':'function','function':{'name':original['recipient'],'arguments':arguments}}]
            elif role=='assistant' and original.get('channel')=='analysis':message.update(content='',reasoning_content=content)
            if original.get('name'):message['name']=original['name']
            messages.append(message)
        result=conversation(messages,row.get('tools'),mode)
        for item in result:
            item['task_id']='OpenResearcher:'+str(row['qid'])
            item['trace_metadata']={'teacher':'GPT-OSS-120B','qid':row['qid'],'chunk_idx':row.get('chunk_idx'),'num_chunks':row.get('num_chunks'),'source_status':row.get('status'),'reference_answer':row.get('answer'),'per_response_verified':False}
        return result
    if schema=='external':return row['_prepared_examples']
    if schema=='nebius':
        if c.get('successful_only',True) and row.get('resolved') not in (True,1):return []
        result=conversation(row.get('trajectory'),row.get('tools'),mode)
        for item in result:item['trace_metadata']={'teacher':'Qwen3-Coder-480B-A35B-Instruct','resolved':row.get('resolved'),'instance_id':row.get('instance_id'),'trajectory_id':row.get('trajectory_id')}
        return result
    if schema=='swe_trace':
        if c.get('successful_only',True) and row.get('resolved') not in (True,1):return []
        metadata=row.get('metadata') or {}
        if isinstance(metadata,str):metadata=json.loads(metadata)
        if not isinstance(metadata,dict):raise ValueError('Expected SWE trace metadata object')
        teacher=metadata.get('teacher_model') or row.get('model')
        result=conversation(row.get('messages'),row.get('tools'),mode)
        for item in result:item['trace_metadata']={'teacher':teacher,'resolved':row.get('resolved'),'instance_id':row.get('instance_id'),'trajectory_id':row.get('trajectory_id',row.get('traj_id')),'repo':row.get('repo'),'repo_license':row.get('license'),'source_dataset':row.get('hf_dataset_name')}
        return result
    if schema=='adp':
        messages=row.get('conversations')
        if isinstance(messages,str):messages=json.loads(messages)
        if not isinstance(messages,list):raise ValueError('Expected ADP conversations list')
        if row.get('system'):messages=[{'role':'system','content':row['system']},*messages]
        result=conversation(messages,row.get('tools'),mode)
        for item in result:item['trace_metadata']={'trajectory_id':row.get('id'),'conversion':'ADP OpenHands SFT','per_response_verified':False}
        return result
    if schema=='solutions':
        solutions=row.get('solutions')
        if not isinstance(solutions,list):raise ValueError('Expected training solutions list')
        return [pair(row.get('problem'),solution,mode) for solution in solutions if isinstance(solution,str) and solution.strip()]
    if schema=='synthetic2':
        result=[]
        for key,responses in row.items():
            if not key.endswith('_responses') or not isinstance(responses,list):continue
            teacher=key[:-len('_responses')];average=row.get(teacher+'_avg_reward')
            if c.get('min_average_reward',0)>0 and (not isinstance(average,(int,float)) or not math.isfinite(average) or average<c['min_average_reward']):continue
            for response in responses:
                item=pair(row.get('prompt'),response,mode);item['trace_metadata']={'teacher':teacher,'source_model_average_reward':average,'per_response_verified':False};result.append(item)
        return result
    if schema=='textarena':
        examples=[]
        for trajectory in row.get('trajectories',[]):
            for example in conversation(trajectory['messages']):
                example['environment_metadata']=trajectory['environment_metadata'];examples.append(example)
        return examples
    if schema=='swe':
        if row.get('resolved') is not True:return []
        return conversation(row.get('messages'),row.get('tools'),mode)
    if schema in ('messages','conversations'):return conversation(row.get(schema),row.get('tools'),mode)
    if schema=='code':return [pair(row.get('input'),row.get('output'),mode)]
    if schema=='math':return [pair(row.get('problem'),row.get('solution'),mode)]
    if schema=='chartqa':
        labels=row.get('label')
        if not isinstance(labels,list) or not labels:raise ValueError('ChartQA label must contain answers')
        return [{**pair(row.get('query'),labels[0]),'_image':row.get('image')}]
    if schema=='preferences':
        if not isinstance(row.get('chosen'),list) or not isinstance(row.get('rejected'),list):raise ValueError('Preference row needs chosen/rejected conversations')
        if not text(row.get('prompt')).strip():raise ValueError('Preference prompt is empty')
        conversation(row['chosen']);conversation(row['rejected'])
        return [{'prompt':text(row.get('prompt')),'chosen':row['chosen'],'rejected':row['rejected']}]
    messages=field(row,c['messages_field'])
    if isinstance(messages,list):result=conversation(messages,row.get('tools'),mode)
    else:result=[pair(field(row,c['prompt_field']),field(row,c['response_field']),mode)]
    if c['target']=='vlm':
        for result_row in result:result_row['_image']=field(row,c['image_field'])
    return result


def generated(c,output=None,cancelled=lambda:False):
    rng=random.Random(c['seed'])
    if c['generator']=='rl-tasks':
        from .rl_rollouts import rows
        yield from rows(c,output,cancelled)
        return
    if c['generator']=='research':
        from .research import rows
        yield from rows(c,output,cancelled)
        return
    if c['generator']=='external':
        from .external_collector import rows
        yield from rows(c,output,cancelled)
        return
    if c['generator']=='openenv':
        from .openenv_runtime import rollouts
        yield from rollouts(c,output,cancelled)
        return
    if c['generator']=='textarena':
        from .interactive import rollouts
        yield from rollouts(c,output,cancelled)
        return
    if c['generator']=='reasoning-core':
        import numpy as np
        try:import reasoning_core as rc
        except ImportError as error:raise ValueError('Reasoning Core unavailable; install requirements-environments.txt in the environment runtime') from error
        from .core_seed import seeded_core
        from faker import Faker
        random.seed(c['seed']);np.random.seed(c['seed']);Faker.seed(c['seed'])
        task=rc.get_task(c['core_task'])
        with seeded_core(task,c['seed']) as generation_date:
            for index in range(c['limit']):
                if cancelled():break
                for attempt in range(32):
                    entry=task.generate_example(level=c['difficulty'],max_tokens=2048,timeout=10)
                    # SQL row ordering is not defined without a total ORDER BY.
                    # Keep upstream scalar questions instead of rewriting gold CSV.
                    if c['core_task']!='table_qa' or entry.metadata.get('is_scalar'):break
                else:raise ValueError('Could not sample an unambiguous scalar SQL task')
                score=float(rc.score_answer(entry.answer,entry))
                if not math.isfinite(score) or score<.999:raise ValueError('Reasoning Core rejected its reference answer')
                yield {'prompt':entry.prompt,'response':str(entry.answer),'reference_score':score,'environment_metadata':{'provider':'reasoning-core','task':c['core_task'],'difficulty':c['difficulty'],'seed':c['seed'],'index':index,'generation_date_utc':generation_date,'seed_control':'python_numpy_faker_gramforge'}}
        return
    if c['generator']=='reasoning-gym':
        try:import reasoning_gym
        except ImportError as error:raise ValueError('Reasoning Gym or one of its dependencies is unavailable: '+str(error)+'. Install requirements-environments.txt in the backend Python') from error
        data=reasoning_gym.create_dataset(c['reasoning_task'],size=c['limit'],seed=c['seed'])
        for row in data:
            if cancelled():break
            score=data.score_answer(answer=row['answer'],entry=row)
            if not math.isfinite(float(score)) or score<.999:raise ValueError('Reasoning Gym rejected its reference answer')
            yield {'prompt':row['question'],'response':row['answer'],'reference_score':float(score),'environment_metadata':{'provider':'reasoning-gym','task':c['reasoning_task'],'seed':c['seed']}}
        return
    for _ in range(c['limit']):
        a,b=rng.randint(-10000,10000),rng.randint(-10000,10000)
        if c['generator']=='arithmetic':yield {'prompt':f'Calculate {a} + ({b}). Return only the integer answer.','response':str(a+b)}
        else:
            tools=[{'name':'add','description':'Add two integers','parameters':{'type':'object','properties':{'a':{'type':'integer'},'b':{'type':'integer'}},'required':['a','b']}}]
            yield {'messages':[{'role':'system','content':'Use the add tool for integer addition.'},{'role':'user','content':f'What is {a} plus {b}?'},{'role':'assistant','content':json.dumps({'name':'add','arguments':{'a':a,'b':b}})},{'role':'tool','content':str(a+b)},{'role':'assistant','content':str(a+b)}],'tools':tools}


def prepare(c,output,metrics,cancelled=lambda:False,rows=None,revision=None):
    output=Path(output);metrics=Path(metrics);output.mkdir(parents=True,exist_ok=True)
    byte_budget=c.get('max_export_mb',512)*2**20
    if shutil.disk_usage(output).free<byte_budget*1.15:raise ValueError('Not enough free disk for the selected export budget; reduce Max export MiB')
    source=None;source_tools=None;schema='custom';target=c['target']
    if c['mode']=='hub':
        source={**dataset(c['dataset_id'])};schema=source['schema'];target=source['target']
        if rows is None:
            from huggingface_hub import HfApi
            from datasets import load_dataset
            info=HfApi().dataset_info(source['repo'],revision=c.get('source_revision') or 'main');revision=info.sha
            if source.get('rl_source') or source.get('has_traces') or source.get('parquet_files') or source['id']=='deepcoder-solutions':
                from .hub_stream import manifest_files
                selected=manifest_files(info,source)
                if selected:source['_parquet_files']=selected
            if source.get('json_sidecars'):
                from .hub_stream import json_sidecars
                source_tools=json_sidecars(source,revision)
            if source.get('parquet',True) or source.get('json_files') or source.get('json_array_files'):
                from .hub_stream import rows as hub_rows
                rows=hub_rows(source,revision)
            else:
                rows=load_dataset(source['repo'],name=source['subset'],split=source['split'],revision=revision,streaming=True)
    elif c['mode']=='generate':
        target=c['target'] if c['generator'] in ('research','rl-tasks') else 'llm';rows=generated(c,output,cancelled) if rows is None else rows
        if c['generator'] in ('reasoning-gym','reasoning-core','textarena','openenv'):
            from importlib.metadata import version
            revision=c['generator']+'-'+version(c['generator'])
        else:revision='rl_task_candidates_v1' if c['generator']=='rl-tasks' else 'research_adapter_v1' if c['generator']=='research' else 'upstream_collector' if c['generator']=='external' else 'mah_builtin_v1'
        schema='external' if c['generator'] in ('external','research','rl-tasks') else 'textarena' if c['generator'] in ('textarena','openenv') else 'messages' if c['generator']=='tool-calls' else 'custom'
    elif rows is None:
        from .trace_import import file_rows
        rows=file_rows(c['local_path'],c.get('import_format','auto'),byte_budget)
    offset=c.get('source_offset',0) if c['mode'] in ('hub','import') else 0
    paths={split:output/(split+'.jsonl') for split in ('train','validation')}
    counts={'train':0,'validation':0};seen=set();scanned=0;filtered=0;invalid=0;diagnostics=[];used_bytes=0;preview=[];task_modes=set();task_candidates=True;task_verified=True
    with opened_rows(rows) as stream,paths['train'].open('x',encoding='utf-8') as train,paths['validation'].open('x',encoding='utf-8') as val:
        for index,row in enumerate(islice(stream,offset,offset+c['limit'])):
            if cancelled():break
            scanned+=1
            try:
                converted=normalize(row,schema,{**c,'_source':source,'_source_tools':source_tools} if source else c)
                if not converted:filtered+=1;continue
                source_id=next((row.get(key) for key in ('instance_id','episode_id','task_id','problem_id','session_id','source_group','id') if row.get(key) is not None),None)
                if source_id is None or schema=='rl_tasks':source_id=converted[0].get('task_id')
                group_key=('task:'+str(source_id)) if source_id is not None else 'prompt:'+text(converted[0].get('prompt'))
                group=hashlib.sha256(group_key.encode()).hexdigest()
                prepared=[]
                for example in converted:
                    if row.get('reference_score') is not None:example['verification']={'reference_score':row['reference_score']}
                    if row.get('environment_metadata'):example['environment_metadata']=row['environment_metadata']
                    image=example.pop('_image',None)
                    if target=='tasks':
                        tm=example.get('task_metadata') or {};task_modes.add(tm.get('modality','llm'));task_candidates=task_candidates and tm.get('native_candidates',True);task_verified=task_verified and tm.get('native_verifier',False)
                    if target=='vlm' or (target=='tasks' and image is not None):
                        if isinstance(image,dict) and isinstance(image.get('bytes'),bytes):image=Image.open(io.BytesIO(image['bytes']))
                        elif isinstance(image,str):
                            path=Path(image).expanduser()
                            if not path.is_absolute():path=Path(c['local_path']).expanduser().parent/path
                            image=Image.open(path)
                        if not isinstance(image,Image.Image):raise ValueError('VLM rows require a decoded image or local image path')
                        if image.width*image.height>16_000_000:raise ValueError('Image exceeds 16 megapixels')
                        # Group by exact pixel content so questions about the same image stay in one split.
                        image=image.convert('RGB')
                        if c.get('generator') not in ('research','rl-tasks') and c.get('import_format')!='research':image.thumbnail((1024,1024))
                        pixels=image.tobytes();image_hash=hashlib.sha256(str(image.size).encode()+pixels).hexdigest();group=group if (c.get('generator') in ('research','rl-tasks') or c.get('import_format')=='research') and source_id is not None else image_hash
                        folder=output/'images';folder.mkdir(exist_ok=True);name=image_hash+'.png';path=folder/name
                        if not path.exists():
                            image.save(path);used_bytes+=path.stat().st_size
                        example['image']=str(path)
                    serialized=json.dumps(example,ensure_ascii=False,allow_nan=False)
                    if len(serialized.encode())>2_000_000:raise ValueError('Converted example exceeds 2 MB; no silent truncation')
                    prepared.append((example,serialized))
                split_hash=hashlib.sha256(f"{c['seed']}:{group}".encode()).hexdigest()
                split='validation' if int(split_hash[:8],16)/2**32<c['validation_fraction'] else 'train'
                handle=val if split=='validation' else train
                for example,serialized in prepared:
                    identity=hashlib.sha256(serialized.encode()).hexdigest()
                    if identity in seen:continue
                    seen.add(identity);used_bytes+=len(serialized.encode())+1
                    if used_bytes>byte_budget:raise ValueError('Export exceeds selected byte budget; collect a smaller sample')
                    example['source_group']=group
                    handle.write(json.dumps(example,ensure_ascii=False,allow_nan=False)+'\n');counts[split]+=1
                    if len(preview)<3:preview.append({key:value[:2000] if isinstance(value,str) else value for key,value in example.items() if key in ('prompt','response','image','source_group','environment_metadata','verification','trace_metadata','task_metadata')})
            except (ValueError,TypeError,KeyError,OSError) as error:
                invalid+=1
                if len(diagnostics)<10:diagnostics.append(f'Row {index+1}: {error}')
            raw_size=(output/'rollouts.jsonl').stat().st_size if (output/'rollouts.jsonl').is_file() else 0
            collector_folder=output/'collector-output'
            if collector_folder.is_dir():raw_size+=sum(path.stat().st_size for path in collector_folder.rglob('*') if path.is_file() and not path.is_symlink())
            if used_bytes+raw_size>byte_budget:raise ValueError('Export and raw rollouts exceed selected byte budget')
            if scanned%10==0:
                train.flush();val.flush();atomic_json(metrics,{'status':'running','stage':'environment_data','scanned':scanned,'counts':counts,'invalid':invalid,'filtered':filtered})
    raw_only=c.get('generator') in ('rl-tasks','research') and scanned>0 and not sum(counts.values()) and (output/'rollouts.jsonl').is_file() and (output/'rollouts.jsonl').stat().st_size>0
    if not sum(counts.values()) and not cancelled() and not raw_only:raise ValueError('No compatible training examples. '+ '; '.join(diagnostics))
    if not counts['train'] and not cancelled() and not raw_only:raise ValueError('No train examples in this small sample; use more rows or set validation fraction to zero')
    result={'raw_only':raw_only,'target':target,'train_path':str(paths['train']),'validation_path':str(paths['validation']) if counts['validation'] else '', 'counts':counts,'scanned':scanned,'invalid':invalid,'filtered':filtered,'diagnostics':diagnostics,'preview':preview,'revision':revision,'source_offset':c.get('source_offset',0),'trace_mode':c.get('trace_mode','preserve'),'source':source,'stopped':cancelled(),'rollouts_path':str(output/'rollouts.jsonl') if (output/'rollouts.jsonl').is_file() else str(output/'collector-output') if (output/'collector-output').is_dir() else None,
        'notes':('RL task pool, not supervised completions. Original prompts and reward/environment specifications are retained. No referenced code, containers or verifiers were executed. External assets and the upstream rollout runner require setup.' if target=='tasks' else 'Portable text SFT preserves tool schemas/calls/results as text context. This is offline data preparation, not online RL or execution of imported tools/code. Split groups keep one trajectory/image together; near-duplicate leakage is not detected.')}
    if target=='tasks' and source and source.get('rl_source'):result['notes']='RL task specifications, not assistant completions. Private reference answers/checks are preserved separately from public prompts; available visual inputs are copied into the owned pool. Capabilities distinguish native answer checks from external environment/verifier requirements. Imported code was not executed.'
    if target=='tasks':result['task_capabilities']={'native_candidates':task_candidates,'native_verified':task_verified,'modalities':sorted(task_modes)}
    if c.get('generator')=='rl-tasks':
        result['source']=c.get('task_source_provenance')
        result['notes']='Actual model candidates from an owned RL task pool. Raw JSONL retains all replies and scores. Rewards are bounded one-shot answer checks, never claimed as code execution or environment rewards. Original private targets/checkers were not sent to the policy.'
    if c.get('generator')=='research':
        import subprocess
        from .research_profiles import profile
        spec=profile(c['environment_profile'])
        result['evaluation_only']=spec['id'] in ('agentdojo','workarena')
        result['source']={'runtime':json.loads((output/'runtime-source.json').read_text()) if (output/'runtime-source.json').is_file() else None,'id':spec['id'],'source':spec['source'],'runner':spec['runner'],'options':json.loads(c['research_options'])}
        if c.get('collector_cwd'):
            try:
                git=subprocess.run(['git','-C',c['collector_cwd'],'rev-parse','HEAD'],capture_output=True,text=True,timeout=3)
                if git.returncode==0 and re.fullmatch('[0-9a-f]{40}',git.stdout.strip()):result['source']['upstream_revision']=git.stdout.strip()
            except (OSError,subprocess.TimeoutExpired):pass
        result['notes']='Research collection preserves task groups and original screenshot coordinates. Rewards describe the upstream episode evaluator, not individual action correctness. Dependency checks are separate from live task verification. Inspect source splits before training.'
    atomic_json(output/'manifest.json',{**result,'config':c,'format':'mah_agent_data_v1'})
    return result
