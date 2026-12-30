"""Native adapters using official instruction verifiers and isolated code scorers."""
import hashlib
import json
import re
import itertools
from importlib.metadata import version
from pathlib import Path
from .catalog import IFBENCH_COMMIT,LCB_COMMIT
from . import code_sandbox


def generate(lm,prompt,kwargs,c):
    from lm_eval.api.instance import Instance
    if c['apply_chat_template']:prompt=lm.apply_chat_template([{'role':'user','content':prompt}])
    return lm.generate_until([Instance(request_type='generate_until',doc={},arguments=(prompt,dict(kwargs)),idx=0,metadata=(c.get('_trace_task'),c.get('_trace_doc_id'),1))])[0]


def verify_instruction(row,response):
    """Ai2 verifier registry and upstream's eight loose response transformations.

    Protocol follows Apache-2.0 allenai/IFBench evaluation_lib.py at IFBENCH_COMMIT.
    """
    from langdetect import DetectorFactory
    DetectorFactory.seed=0
    from ifbench.instructions_registry import INSTRUCTION_DICT
    lines=response.split('\n');first='\n'.join(lines[1:]).strip();last='\n'.join(lines[:-1]).strip();both='\n'.join(lines[1:-1]).strip()
    candidates=[response,response.replace('*',''),first,last,both,first.replace('*',''),last.replace('*',''),both.replace('*','')]
    strict=[];loose=[]
    for identifier,args in zip(row['instruction_id_list'],row['kwargs']):
        instruction=INSTRUCTION_DICT[identifier](identifier);instruction.build_description(**{k:v for k,v in args.items() if v is not None})
        if instruction.get_instruction_args() and 'prompt' in instruction.get_instruction_args():instruction.build_description(prompt=row['prompt'])
        strict.append(bool(response.strip()) and instruction.check_following(response))
        loose.append(any(r.strip() and instruction.check_following(r) for r in candidates))
    return {'prompt_level_strict_acc':int(all(strict)),'prompt_level_loose_acc':int(all(loose)),
            'strict_constraints':strict,'loose_constraints':loose}


def ifbench(lm,c,kwargs,output,cancelled):
    if version('ifbench')!='0.2.0':raise ValueError('Install the pinned IFBench extension')
    from ifbench import data_path
    path=data_path();raw=path.read_bytes();data=[json.loads(line) for line in raw.decode().splitlines() if line]
    docs=data[:c['limit']] if c['limit'] else data;records=[];strict=[];loose=[]
    for index,row in enumerate(docs):
        if cancelled():raise InterruptedError('Stopped by user')
        response=generate(lm,row['prompt'],kwargs,{**c,'_trace_doc_id':index});score=verify_instruction(row,response)
        strict.extend(score['strict_constraints']);loose.extend(score['loose_constraints'])
        records.append({'doc_id':index,'prompt':row['prompt'],'response':response,'instruction_ids':row['instruction_id_list'],'instruction_kwargs':row['kwargs'],'scores':score})
    values={key:sum(r['scores'][key] for r in records)/len(records) for key in ('prompt_level_strict_acc','prompt_level_loose_acc')}
    values.update(inst_level_strict_acc=sum(strict)/len(strict),inst_level_loose_acc=sum(loose)/len(loose))
    return raw_result('ifbench',values,records,len(data),{'commit':IFBENCH_COMMIT,'dataset_sha256':hashlib.sha256(raw).hexdigest(),'generation_kwargs':kwargs,'num_fewshot':0,'verifier_seed':0})


def raw_result(task,values,records,total,config):
    return {'results':{task:{key+',none':float(value) for key,value in values.items()}},'n-samples':{task:{'original':total,'effective':len(records)}},
            'versions':{task:config.get('commit','0.3.1')},'n-shot':{task:0},'configs':{task:config},'samples':{task:records},'higher_is_better':{task:{key:True for key in values}}}


def coding(lm,task,c,kwargs,output,cancelled):
    if version('evalplus')!='0.3.1':raise ValueError('Install the pinned EvalPlus extension')
    from .runner import clean
    if not code_sandbox.status()['ready']:raise ValueError('Build the isolated code benchmark sandbox before running coding tasks')
    dataset='humaneval' if task=='evalplus_humaneval' else 'mbpp'
    revision=None;digest_state=hashlib.sha256()
    if task=='livecodebench_v6':
        from huggingface_hub import HfApi
        revision=HfApi().dataset_info('livecodebench/code_generation_lite').sha
        data=stream_lcb(c,revision)
        docs=itertools.islice(data,c['limit']) if c['limit'] else data
        total=None
    else:
        from evalplus.data import get_human_eval_plus,get_mbpp_plus
        data=list((get_human_eval_plus() if dataset=='humaneval' else get_mbpp_plus()).values())
        total=len(data);docs=data[:c['limit']] if c['limit'] else data
    records=[]
    for index,problem in enumerate(docs):
        if cancelled():raise InterruptedError('Stopped by user')
        if task=='evalplus_mbpp':
            from evalplus.data.mbpp import mbpp_serialize_inputs
            problem={**problem,**{kind+'_input':mbpp_serialize_inputs(problem['task_id'],problem[kind+'_input']) for kind in ('base','plus')}}
        digest_state.update(json.dumps(clean(problem),sort_keys=True).encode())
        if task=='livecodebench_v6':
            prompt='Solve the following programming problem in Python. Return only the complete code, with no explanation.\n'+problem['question_content']+'\n'+problem.get('starter_code','')
        else:prompt=problem['prompt'] if not c['apply_chat_template'] else 'Complete this Python programming task. Return the complete function and needed imports, without explanation.\n'+problem['prompt']
        response=generate(lm,prompt,kwargs,{**c,'_trace_doc_id':problem.get('task_id',problem.get('question_id',index))})
        if task=='livecodebench_v6':
            blocks=re.findall(r'```(?:python)?\s*\n(.*?)```',response,re.S);solution=blocks[-1] if blocks else response
            payload={'engine':'livecodebench','solution':solution,'problem':clean(problem)}
        else:
            from evalplus.sanitize import sanitize
            solution=sanitize(response if c['apply_chat_template'] else problem['prompt']+response,entrypoint=problem['entry_point'])
            payload={'engine':'evalplus','dataset':dataset,'solution':solution,'problem':clean(problem)}
        verdict=code_sandbox.grade(payload,output,cancelled)
        # No reference solution, hidden tests, or private expected outputs are sent to the model.
        records.append({'doc_id':problem.get('task_id',problem.get('question_id',index)),'prompt':prompt,'response':response,'solution':solution,'verdict':verdict})
    if not records:raise ValueError('No code problems match this release/date window')
    values={'pass@1':sum(r['verdict']['passed'] for r in records)/len(records)} if task=='livecodebench_v6' else {
      'pass@1_base':sum(r['verdict']['base']['passed'] for r in records)/len(records),'pass@1_plus':sum(r['verdict']['passed'] for r in records)/len(records)}
    return raw_result(task,values,records,total if c['limit'] else len(records),{'commit':LCB_COMMIT if task=='livecodebench_v6' else 'evalplus-0.3.1','evaluated_items_sha256':digest_state.hexdigest(),'dataset_revision':revision,'release':'release_v6' if task=='livecodebench_v6' else 'default',
       'date_window':[c.get('code_start_date',''),c.get('code_end_date','')],'prompt_variant':'studio_full_solution_v1' if c['apply_chat_template'] or task=='livecodebench_v6' else 'base_completion',
       'generation_kwargs':kwargs,'sandbox':code_sandbox.status(),'attempts_per_problem':1})


def stream_lcb(c,revision):
    """Exact release_v6 file set, streamed without dataset scripts or host unpickling."""
    import requests
    from huggingface_hub import hf_hub_url
    for filename in ['test.jsonl',*[f'test{i}.jsonl' for i in range(2,7)]]:
        url=hf_hub_url('livecodebench/code_generation_lite',filename,repo_type='dataset',revision=revision)
        with requests.get(url,stream=True,timeout=(15,60)) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line:continue
                row=json.loads(line);day=row['contest_date'][:10]
                if c.get('code_start_date') and day<c['code_start_date']:continue
                if c.get('code_end_date') and day>c['code_end_date']:continue
                yield row


def math500(lm,c,kwargs,output,cancelled):
    from datasets import load_dataset
    if version('math-verify')!='0.9.0':raise ValueError('Install Math-Verify 0.9.0 with the compatible ANTLR 4.9.3 runtime')
    from math_verify import parse,verify
    revision='6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be'  # Reproducible, including cached offline runs.
    data=load_dataset('HuggingFaceH4/MATH-500',split='test',revision=revision)
    records=[]
    for index,row in enumerate(data):
        if c['limit'] is not None and index>=c['limit']:break
        if cancelled():raise InterruptedError('Stopped by user')
        prompt='Solve the following problem. Put your final answer in \\boxed{}.\n'+row['problem']
        response=generate(lm,prompt,kwargs,{**c,'_trace_doc_id':index})
        reference=parse('\\boxed{'+str(row['answer'])+'}')
        if not reference:raise ValueError('Reference answer could not be parsed by Math-Verify')
        score=int(verify(reference,parse(response)))
        records.append({'doc_id':index,'doc':dict(row),'prompt':prompt,'response':response,'math_verify':score})
    return raw_result('math500_math_verify',{'math_verify':sum(r['math_verify'] for r in records)/len(records)},records,len(data),
      {'commit':'Math-Verify-0.9.0','dataset_revision':revision,'dataset_fingerprint':data._fingerprint,'prompt_variant':'studio_math500_boxed_v1','generation_kwargs':kwargs,'num_fewshot':0})
