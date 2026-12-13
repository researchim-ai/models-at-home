"""Preserve RL task contracts; answers/checks are never emitted as assistant targets."""
import base64
import hashlib
import io
import json
import tarfile
from pathlib import PurePosixPath


def boxed(text):
    if not isinstance(text,str):return None
    positions=[];start=0
    while True:
        index=text.find('\\boxed{',start)
        if index<0:break
        begin=index+7;depth=1;end=begin
        while end<len(text) and depth:
            if text[end]=='{':depth+=1
            elif text[end]=='}':depth-=1
            end+=1
        if depth==0:positions.append(text[begin:end-1])
        start=begin
    return positions[-1] if positions else None


def parsed(value):
    if isinstance(value,str):
        try:return json.loads(value)
        except ValueError:return value
    return value


def bundle_instruction(value):
    if isinstance(value,str):value=base64.b64decode(value,validate=True)
    if not isinstance(value,bytes) or len(value)>1_500_000:raise ValueError('Task bundle must be compressed bytes <=1.5 MB; use an upstream task downloader for larger bundles')
    # Read only bounded regular instruction members. Never extract or execute archives.
    with tarfile.open(fileobj=io.BytesIO(value),mode='r|gz') as archive:
        total=0
        for index,member in enumerate(archive):
            total+=member.size
            if total>16_000_000:raise ValueError('Expanded task bundle exceeds 16 MB')
            if index>1000:raise ValueError('Too many members in task bundle')
            path=PurePosixPath(member.name)
            if path.is_absolute() or '..' in path.parts:raise ValueError('Unsafe task bundle member path')
            if path.name not in ('instruction.md','task.yaml') or not member.isfile():continue
            if member.size>100000:raise ValueError('Task instruction exceeds 100 KB')
            text=archive.extractfile(member).read(100001).decode('utf-8')
            if path.name=='task.yaml':
                import yaml
                spec=yaml.safe_load(text)
                text=spec.get('instruction','') if isinstance(spec,dict) else ''
            if isinstance(text,str) and text.strip():return text,base64.b64encode(value).decode()
    raise ValueError('Task bundle has no readable instruction.md or task.yaml instruction')


def normalize(row,c):
    source=c['_source'];recipe=source['recipe'];verifier=source['verifier'];reference=None;image=None
    prompt=None;messages=None;extra={};prompt_available=True
    if recipe=='dapo':
        messages=row.get('prompt');reference=(row.get('reward_model') or {}).get('ground_truth')
    elif recipe in ('qa','problem_answer','bigmath'):
        prompt=row.get('question',row.get('problem',row.get('prompt')))
        reference=row.get('final_answer',row.get('answer'))
    elif recipe in ('numina','math_solution'):
        prompt=row.get('problem');reference=boxed(row.get('solution'))
    elif recipe=='gsm8k':
        prompt=row.get('question');answer=row.get('answer','');reference=answer.rsplit('####',1)[1].strip() if '####' in answer else None
    elif recipe=='countdown':
        nums=row.get('nums');target=row.get('target')
        if not isinstance(nums,list) or not nums or any(type(n) is not int or n<=0 for n in nums) or type(target) is not int:raise ValueError('Invalid Countdown numbers/target')
        prompt=f'Use every number in {nums} exactly once with +, -, *, / and parentheses to make {target}. Return the expression inside <answer>...</answer>.'
        reference=target;extra={'nums':nums,'target':target}
    elif recipe=='reverse':
        original=row.get('prompt')
        if not isinstance(original,str):raise ValueError('Reverse-Text needs a string prompt')
        prompt='Reverse the following text character by character. Return the reversed text as a JSON object with an answer key.\nText (JSON): '+json.dumps(original,ensure_ascii=False)
        reference=original[::-1]
    elif recipe=='arc':
        choices=row['choices'];prompt=row['question']+'\n'+'\n'.join(str(label)+': '+text for label,text in zip(choices['label'],choices['text']))+'\nReturn the answer label.';reference=row['answerKey']
    elif recipe=='boolq':
        prompt='Passage:\n'+row['passage']+'\nQuestion: '+row['question']+'\nReturn yes or no.'
        if type(row.get('answer')) is not bool:raise ValueError('BoolQ answer must be boolean')
        reference='yes' if row['answer'] else 'no'
    elif recipe=='hotpot':
        prompt='Documents (JSON):\n'+json.dumps(row['context'],ensure_ascii=False)+'\nQuestion: '+row['question'];reference=row['answer']
    elif recipe in ('geometry','chartqa'):
        prompt=row.get('problem',row.get('query'));reference=row.get('answer',row.get('label'))
        images=row.get('images') if recipe=='geometry' else [row.get('image')]
        if not isinstance(images,list) or len(images)!=1 or images[0] is None:raise ValueError('This visual task adapter requires exactly one image')
        image=images[0]
    elif recipe=='responses':
        params=row.get('responses_create_params') or {};messages=params.get('input');extra={'agent_ref':row.get('agent_ref')}
        if source['id']=='rl-nemotron-reasoninggym' and row.get('answer') is not None:
            reference=row['answer'];verifier='exact_text'
        # Other NeMo tasks retain expected state and instruction constraints, but need their real resource server to score.
    elif recipe=='intellect':
        prompt=row.get('question');reference=row.get('answer');extra={'info':parsed(row.get('info'))}
    elif recipe=='prime_code':prompt=row.get('prompt')
    elif recipe=='apps':prompt=row.get('question');extra={'starter_code':row.get('starter_code'),'tests':parsed(row.get('input_output'))}
    elif recipe=='codecontests':prompt=row.get('description')
    elif recipe=='codeforces':
        prompt='\n\n'.join(str(row.get(k) or '') for k in ('title','description','input_format','output_format'))
    elif recipe=='task_bundle':
        prompt,encoded=bundle_instruction(row.get('task_binary'));extra={'task_path':row.get('path'),'task_binary_base64':encoded}
    elif recipe=='agentgym':
        index=row.get('task_index',row.get('item_id',row.get('id',row.get('task_id'))))
        if index is None:raise ValueError('AgentGym record has no task index')
        prompt=f"AgentGym {source['subset']} training task {index}. Initial observation must be obtained from its configured environment server."
        extra={'environment':source['subset'],'task_index':index};prompt_available=False
    else:raise ValueError('Unknown RL task recipe')
    if recipe=='responses' and isinstance(messages,list):
        # Calendar and other next-turn tasks can contain historical assistant/tool messages.
        # Retain them as public context, never as supervised completions.
        prompt='Public conversation history (JSON):\n'+json.dumps(messages,ensure_ascii=False,allow_nan=False)
        messages=[{'role':'user','content':prompt}]
    if messages is not None:
        if not isinstance(messages,list) or not messages:raise ValueError('Expected nonempty task messages')
        if any(not isinstance(m,dict) or m.get('role') not in ('system','developer','user') or not isinstance(m.get('content'),str) for m in messages):
            raise ValueError('Task prompt must contain only text system/developer/user messages, without assistant targets')
        prompt='\n\n'.join(m['role'].upper()+': '+m['content'] for m in messages)
    if not isinstance(prompt,str) or not prompt.strip():raise ValueError('No public task instruction found')
    if isinstance(reference,list):
        if not reference:reference=None
        elif any(not isinstance(v,(str,int,float)) for v in reference):raise ValueError('Unsupported reference answers')
    if verifier!='countdown' and reference is None:verifier='external'
    original={k:v for k,v in row.items() if k not in ('image','images','task_binary')}
    # No solutions are used as targets; original source constraints/checkers stay in the private task contract.
    identity=next((row[k] for k in ('problem_id','id','uuid','path') if row.get(k) is not None),None)
    if identity is None:
        fingerprint=prompt.encode()
        if image is not None:
            if isinstance(image,dict) and isinstance(image.get('bytes'),bytes):fingerprint+=image['bytes']
            else:
                from PIL import Image
                if not isinstance(image,Image.Image):raise ValueError('Expected a decoded image or image bytes for a visual task')
                if image.width*image.height>16_000_000:raise ValueError('Visual task exceeds 16 megapixels')
                fingerprint+=str(image.size).encode()+image.tobytes()
        identity=hashlib.sha256(fingerprint).hexdigest()
    key=source['repo']+':'+source['subset']+':'+str(identity)
    spec={'version':'mah_rl_task_v1','domain':source['domain'],'verifier':verifier,'reference':reference,'public_prompt':prompt,'source_record':original,**extra}
    meta={'collection':source['repo'],'subset':source['subset'],'source_split':source['split'],'domain':source['domain'],'verifier':verifier,'native_verifier':verifier!='external','native_candidates':prompt_available,'modality':'vlm' if image is not None else 'llm','completion_available':False,'runtime_connected':False}
    result={'prompt':prompt,'messages':messages or [{'role':'user','content':prompt}],'task_id':key,'task_spec':spec,'task_metadata':meta}
    if isinstance(reference,(str,int,float)) and not isinstance(reference,bool):result['answer']=str(reference)  # Private reference label for explicit RL field mapping, never an SFT completion.
    if image is not None:result['_image']=image
    return [result]
