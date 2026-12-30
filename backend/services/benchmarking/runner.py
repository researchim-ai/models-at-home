"""Run pinned lm-eval tasks, retaining partial results and original sample scores."""
import hashlib
import json
import math
import re
from pathlib import Path
import subprocess
import sys
import time
from importlib.metadata import version
from backend.paths import atomic_json
from backend.services.lab import model_io
from .catalog import TASKS,VERSION,REQUIREMENT,EXTRA_REQUIREMENTS
from . import protocol as rules


def clean(value):
    if isinstance(value,dict):return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [clean(v) for v in value]
    if isinstance(value,float):return value if math.isfinite(value) else None
    if value is None or isinstance(value,(str,int,bool)):return value
    if callable(value):return getattr(value,'__module__','')+'.'+getattr(value,'__qualname__',type(value).__name__)
    if hasattr(value,'tolist'):return clean(value.tolist())
    return str(value)


def normalize(raw,benchmark):
    rows=[];group_names=set(raw.get('groups',{}))
    for task,values in {**raw.get('results',{}),**raw.get('groups',{})}.items():
        for metric,value in values.items():
            if ',' not in metric or '_stderr' in metric or not isinstance(value,(int,float)) or not math.isfinite(value):continue
            stderr=values.get(metric.split(',')[0]+'_stderr,'+metric.split(',',1)[1]) if ',' in metric else values.get(metric+'_stderr')
            rows.append({'benchmark':benchmark,'task':task,'metric':metric,'value':float(value),'stderr':float(stderr) if isinstance(stderr,(float,int)) and math.isfinite(stderr) else None,
                         'samples':raw.get('n-samples',{}).get(task,{}).get('effective'), 'group':task in group_names,
                         'ci95':rules.interval(float(value),raw.get('n-samples',{}).get(task,{}).get('effective')) if metric.split(',')[0] in ('acc','acc_norm','exact_match','math_verify','pass@1','pass@1_base','pass@1_plus') else None,
                         'higher_is_better':raw.get('higher_is_better',{}).get(task,{}).get(metric.split(',')[0],True)})
    return rows


def install(output,progress,cancelled):
    # Fixed official dependency only. No caller-controlled shell/package arguments.
    command=[sys.executable,'-m','pip','install',REQUIREMENT,*EXTRA_REQUIREMENTS]
    log=Path(output)/'install.log'
    with log.open('w') as stream:
        process=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT)
        while process.poll() is None:
            if cancelled():
                process.terminate()
                try:process.wait(timeout=5)
                except subprocess.TimeoutExpired:process.kill();process.wait()
                return {'stopped':True}
            progress({'status':'running','phase':'installing','message':REQUIREMENT});time.sleep(.5)
    if process.returncode:raise ValueError('Harness installation failed: '+log.read_text(errors='replace')[-4000:])
    return {'installed':REQUIREMENT,'python':sys.executable,'note':'Restart readiness check before launching benchmarks.'}


def run(c,output,progress,cancelled):
    from .traces import Writer
    output=Path(output);writer=Writer(output,c.get('max_trace_mb',128),c.get('log_samples',True))
    try:
        if c.get('model_repo_id'):
            from .models import resolve
            c=resolve(c,output,progress,cancelled)
        return _run(c,output,progress,cancelled,writer)
    finally:writer.close()


def _run(c,output,progress,cancelled,writer):
    if version('lm_eval')!=VERSION:raise ValueError('Install '+REQUIREMENT+' in this worker environment')
    from lm_eval import simple_evaluate
    from lm_eval.models.huggingface import HFLM
    from lm_eval.tasks import TaskManager
    import torch
    output=Path(output);start=time.monotonic();manager=TaskManager()
    missing=[task for task in c['tasks'] if TASKS[task]['engine']=='lm_eval' and task!='mah_aime26' and task not in manager.all_tasks]
    if missing:raise ValueError('Tasks unavailable in the installed harness: '+', '.join(missing))
    issues=rules.violations(c)
    if issues:raise ValueError('; '.join(issues))
    progress({'status':'running','phase':'loading_model','total_tasks':len(c['tasks']),'completed_tasks':0})
    model,tokenizer,device=model_io.load(c)
    # lm-eval passes a total max_length for each padded batch. A checkpoint's
    # max_new_tokens takes precedence over that value in Transformers (e.g. Qwen).
    # This model belongs to the worker. Keep the checkpoint on disk untouched.
    if getattr(model, 'generation_config', None) is not None:
        model.generation_config.max_new_tokens = None
        model.generation_config.min_new_tokens = None
        model.generation_config.min_length = 0
    if c['apply_chat_template'] and not getattr(tokenizer,'chat_template',None):raise ValueError('This tokenizer has no chat template. Select raw benchmark prompts or use a compatible model.')
    context=c['context_tokens'];native_context=getattr(model.config,'max_position_embeddings',getattr(model.config,'n_positions',context))
    if isinstance(native_context,int) and context>native_context:raise ValueError(f'Context limit {context} exceeds model context {native_context}')
    lm=HFLM(pretrained=model,tokenizer=tokenizer,backend='causal',device=device,batch_size=c['batch_size'],max_length=context,trust_remote_code=False,think_end_token=None)
    from .telemetry import Telemetry
    telemetry=Telemetry(model,tokenizer,writer)
    if device=='cuda':torch.cuda.reset_peak_memory_stats()
    completed_requests=[0];current=[''];done=[0];counters={'context_overflows':0}
    # Request counts are model calls, not dataset examples; multiple-choice tasks score several choices.
    for method in ('loglikelihood','loglikelihood_rolling','generate_until'):
        original=getattr(lm,method)
        def monitored(requests,*args,_original=original,_method=method,**kwargs):
            values=[];width=max(1,c['batch_size']) if _method=='generate_until' else 32
            for offset in range(0,len(requests),width):
                if cancelled():raise InterruptedError('Stopped by user')
                chunk=requests[offset:offset+width];contexts=[]
                for index,request in enumerate(chunk):
                    args_=request.args;gen=isinstance(args_[1],dict) if len(args_)>1 else False
                    if _method!='loglikelihood_rolling':rules.check_prompt(lm,args_[0],args_[1] if gen else {},c,counters,generating=gen,continuation=args_[1] if len(args_)>1 and isinstance(args_[1],str) else '')
                    context={'benchmark':current[0],'task':request.task_name or current[0],'doc_id':request.doc_id,'request_id':completed_requests[0]+index,'prompt':args_[0]}
                    contexts.append(context)
                    if gen:writer.write({**context,'event':'generation_started','timestamp':time.time(),'generation_kwargs':clean(args_[1])})
                telemetry.context={k:v for k,v in contexts[0].items() if k!='prompt'}
                telemetry.last_counts=[];telemetry.last_ttft=None;telemetry.last_input=None;telemetry.last_input_tokens=None;telemetry.last_output=None
                started_request=time.monotonic();outputs=_original(chunk,*args,**kwargs);elapsed=time.monotonic()-started_request;telemetry.request_seconds+=elapsed;telemetry.requests+=len(chunk)
                for index,(request,value) in enumerate(zip(chunk,outputs)):
                    context=contexts[index];gen=_method=='generate_until';event={**context,'event':'generated' if gen else 'likelihood','timestamp':time.time(),'batch_seconds':elapsed,'batch_requests':len(chunk),'latency_seconds':elapsed if len(chunk)==1 else None}
                    if gen:
                        raw=str(value);tag=c.get('think_end_token','');found=bool(tag and tag in raw);reasoning,final=raw.rsplit(tag,1) if found else ('',raw)
                        final=final.strip() if found else final
                        count=len(lm.tok_encode(raw));telemetry.estimated_tokens+=count;telemetry.generated_requests+=1
                        native=telemetry.last_counts[0] if len(chunk)==1 and len(telemetry.last_counts)==1 else None
                        event.update(model_input=telemetry.last_input if len(chunk)==1 else None,model_input_tokens=telemetry.last_input_tokens if len(chunk)==1 else None,native_output=telemetry.last_output if len(chunk)==1 else None,output=raw,reasoning=reasoning,final_answer=final,reasoning_boundary_found=found,output_tokens=native if native is not None else count,tokens_estimated=native is None,
                                     generation_budget_reached=(native if native is not None else count)>=request.args[1].get('max_gen_toks',c['max_new_tokens']),ttft_seconds=telemetry.last_ttft if len(chunk)==1 else None)
                        values.append(final)
                    else:
                        event.update(continuation=request.args[1] if len(request.args)>1 else '',score=clean(value));values.append(value)
                    writer.write(event)
                completed_requests[0]+=len(chunk);writer.stats=telemetry.summary();writer.flush()
                progress({'status':'running','phase':'evaluating','current_task':current[0],'completed_tasks':done[0],'total_tasks':len(c['tasks']),'completed_requests':completed_requests[0]})
            return values
        setattr(lm,method,monitored)
    protocol={key:c.get(key) for key in ('tasks','limit','num_fewshot','apply_chat_template','context_tokens','max_new_tokens','seed','device','batch_size','generation_policy','sampling','temperature','top_p','overflow_policy','think_end_token','code_start_date','code_end_date')}
    result={'engine':'lm-eval + official verifiers + Docker code scorers','harness_version':VERSION,'model_path':c['model_path'],'protocol':protocol,'protocol_schema':2,'protocol_sha256':rules.fingerprint(protocol),
            'partial_run':c['limit'] is not None,'tasks':[],'rows':[],'sample_preview':[],'completed_tasks':0,'total_tasks':len(c['tasks']),
            'model_source':{'repo_id':c.get('model_repo_id'),'revision':c.get('model_revision')},'samples_truncated':False,'context_overflows':0,'note':'Subsets are debugging results. Long-context truncation and controlled output budgets change the protocol. Code pass@1 uses one attempt, not best-of-N. Compare resolved task config hashes, not benchmark names alone.'}
    used=0;budget=c['max_export_mb']*2**20
    with (output/'records.jsonl').open('w',encoding='utf-8') as records:
        for task in c['tasks']:
            if cancelled():break
            previous_overflows = counters['context_overflows']
            current[0]=task;task_start=time.monotonic();progress({'status':'running','phase':'preparing_task','current_task':task,'completed_tasks':done[0],'total_tasks':len(c['tasks']),'completed_requests':completed_requests[0]})
            try:
                entry=manager.task_index.get(task)
                upstream=dict(entry.cfg) if entry else {}
                gen_kwargs=rules.generation(c,task,upstream)
                engine=TASKS[task]['engine']
                if engine in ('bbeh','matharena'):
                    from .frontier import bbeh,matharena
                    raw=(bbeh if engine=='bbeh' else matharena)(lm,task,c,gen_kwargs,output,cancelled)
                elif engine=='math_verify':
                    from .extra_tasks import math500
                    raw=math500(lm,c,gen_kwargs,output,cancelled)
                elif engine=='ifbench':
                    from .extra_tasks import ifbench
                    raw=ifbench(lm,c,gen_kwargs,output,cancelled)
                elif engine=='code_sandbox':
                    from .extra_tasks import coding
                    raw=coding(lm,task,c,gen_kwargs,output,cancelled)
                else:
                    from .data_sources import definition
                    selected=[definition(task,manager)]
                    if task=='mah_aime26':
                        from lm_eval.tasks._yaml_loader import load_yaml
                        config=load_yaml(str(manager.task_index['aime25'].yaml_path))
                        config.update(task='mah_aime26',dataset_path='math-ai/aime26',dataset_kwargs={'revision':'79037aebdb6580008fb960d17cb21fd3099083e3'},num_fewshot=0)
                        selected=[config]
                    raw=simple_evaluate(model=lm,tasks=selected,task_manager=manager,limit=c['limit'],num_fewshot=c['num_fewshot'],
                        apply_chat_template=c['apply_chat_template'],fewshot_as_multiturn=False,
                        gen_kwargs=gen_kwargs,log_samples=c['log_samples'],bootstrap_iters=1000,
                        random_seed=c['seed'],numpy_random_seed=c['seed'],torch_random_seed=c['seed'],fewshot_random_seed=c['seed'],confirm_run_unsafe_code=False)
                if raw is not None and not c['log_samples']:raw.pop('samples',None)
                if raw is None:raise ValueError('Harness returned no results')
                item_hashes={}
                for leaf,items in raw.get('samples',{}).items():
                    for item in items:
                        value=item.get('doc_hash') or hashlib.sha256(json.dumps(clean(item.get('doc',{'prompt':item.get('prompt')})),sort_keys=True).encode()).hexdigest()
                        item_hashes[leaf+':'+str(item.get('doc_id'))]=value
                items_sha=hashlib.sha256(json.dumps(item_hashes,sort_keys=True).encode()).hexdigest() if item_hashes else None
                rows=normalize(raw,task)
                if not rows:
                    raise ValueError('The benchmark returned no finite scores. Check the dataset and scoring configuration.')
                sample_count=0
                for leaf,samples in raw.get('samples',{}).items():
                    for sample in samples:
                        row=clean({'benchmark':task,'task':leaf,**sample})
                        verdict=sample.get('verdict',{});scores=sample.get('scores') or {k:sample[k] for k in sample.get('metrics',[]) if k in sample} or {k:sample[k] for k in ('math_verify','exact_match','acc','acc_norm') if k in sample}
                        numeric=[v for v in scores.values() if isinstance(v,(int,float)) and not isinstance(v,bool)]
                        outcome='pass' if verdict.get('passed') is True else 'fail' if verdict.get('passed') is False else 'pass' if numeric and all(v==1 for v in numeric) else 'partial' if numeric and any(v>0 for v in numeric) else 'fail' if numeric else 'unknown'
                        writer.write({'event':'graded','benchmark':task,'task':leaf,'doc_id':sample.get('doc_id'),'timestamp':time.time(),'outcome':outcome,'sample':row})
                        encoded=(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n').encode()
                        if used+len(encoded)<=budget:
                            records.write(encoded.decode());used+=len(encoded)
                        else:result['samples_truncated']=True
                        if sample_count<3:
                            preview=json.dumps(row,ensure_ascii=False)
                            result['sample_preview'].append(row if len(preview)<40000 else {'benchmark':task,'task':leaf,'preview_truncated':True,'preview':preview[:40000]})
                        sample_count+=1
                details={key:raw.get(key,{}) for key in ('results','groups','versions','n-shot','n-samples','higher_is_better','configs')}
                atomic_json(output/(task+'-harness.json'),clean(details))
                result['rows'].extend(rows)
                result['tasks'].append({'id':task,'status':'completed','seconds':time.monotonic()-task_start,'versions':clean(raw.get('versions',{})),
                    'fewshot':raw.get('n-shot',{}),'sample_counts':raw.get('n-samples',{}),'evaluation_items_sha256':items_sha,'generation_kwargs':gen_kwargs,'context_overflows':counters['context_overflows'] - previous_overflows, 'config_sha256':hashlib.sha256(json.dumps(clean(raw.get('configs',{})),sort_keys=True).encode()).hexdigest()})
            except InterruptedError:
                telemetry.restore()
                result['status']='stopped';result['elapsed_seconds']=time.monotonic()-start
                atomic_json(output/'result.json',clean(result));raise
            except Exception as error:
                writer.write({'event':'error','benchmark':task,'task':task,'doc_id':None,'timestamp':time.time(),'outcome':'error','error':str(error)[:3000]})
                result['tasks'].append({'id':task,'status':'error','error':str(error)[:3000],'seconds':time.monotonic()-task_start})
                if isinstance(error,torch.OutOfMemoryError):
                    if torch.cuda.is_available():torch.cuda.empty_cache()
            writer.stats=telemetry.summary();writer.flush()
            done[0]+=1;result['completed_tasks']=done[0];result['elapsed_seconds']=time.monotonic()-start
            result['context_overflows']=counters['context_overflows'];result['protocol_sha256']=rules.fingerprint(protocol,{t['id']:{'config':t.get('config_sha256'),'items':t.get('evaluation_items_sha256'),'versions':t.get('versions')} for t in result['tasks']})
            result['status']='running';atomic_json(output/'result.json',clean(result));records.flush()
        failed=sum(t['status']=='error' for t in result['tasks'])
        result['status']='stopped' if cancelled() else 'error' if failed==len(result['tasks']) and failed else 'partial' if failed else 'completed'
        result['failed_tasks']=failed;result['elapsed_seconds']=time.monotonic()-start
        result['performance']=telemetry.summary()
        result['trace_summary']={'enabled':writer.enabled,'count':writer.count,'bytes':writer.size,'truncated':writer.truncated}
        if device=='cuda':result['performance']['peak_torch_vram_gib']=torch.cuda.max_memory_allocated()/2**30
        writer.stats=dict(result['performance'])
        result['metrics']={'successful_tasks':len(result['tasks'])-failed,'failed_tasks':failed,'model_requests':completed_requests[0]}
        atomic_json(output/'result.json',clean(result))
        if result['tasks'] and failed==len(result['tasks']):
            telemetry.restore();raise ValueError('All selected benchmarks failed; inspect per-task errors and the worker log')
    telemetry.restore()
    return clean(result)
