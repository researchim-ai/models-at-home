"""Durable serial queue, admitted against free resources and existing owned workers."""
import json
from pathlib import Path
import threading
import time
import uuid
import subprocess
from filelock import FileLock
import psutil
from backend.paths import atomic_json,safe_id
from backend.services import processes
from .inventory import read

_threads={};_closing={};_guard=threading.Lock()


def adapter(kind):
    from backend.routes import training,vlm,vla,diffusion,environments,world_models,lab
    return {'llm':(training.TrainingRequest,training.start_training),
            'vlm':(vlm.VLMTrainingRequest,vlm.start_vlm_training),'vla':(vla.VLATrainingRequest,vla.start),
            'diffusion':(diffusion.DiffusionRequest,diffusion.start),'environment':(environments.DataRequest,environments.prepare_data),
            'evaluation':(lab.EvaluationRequest,lab.start_evaluation),'interpretability':(lab.InterpretRequest,lab.start_interpretability),
            'data_audit':(lab.AuditRequest,lab.start_audit),
            'benchmarking':(lab.BenchmarkRequest,lab.start_benchmark),'agent_benchmark':(lab.AgentBenchmarkRequest,lab.agent_benchmark_start),
            'world':(world_models.WorldRequest,world_models.start),
            'data_mix':(lab.MixRequest,lab.start_mix),'data_version':(lab.VersionRequest,lab.start_version)}[kind]


def validate(kind,payload):
    cls,_=adapter(kind)
    if not isinstance(payload,dict):raise ValueError('Queue configuration must be an object')
    unknown=set(payload)-set(cls.model_fields)
    if unknown:raise ValueError('Unknown configuration fields: '+', '.join(sorted(unknown)))
    return cls.model_validate(payload).model_dump()


def folder(root):
    path=root/'.lab';path.mkdir(exist_ok=True,parents=True);return path


def state(root):
    path=folder(root)/'queue.json'
    if not path.exists():return {'enabled':False,'entries':[]}
    value=json.loads(path.read_text())
    if not isinstance(value,dict) or type(value.get('enabled')) is not bool or not isinstance(value.get('entries'),list):raise ValueError('Queue state is invalid; the file has been preserved for recovery')
    return value


def lock(root):return FileLock(str(folder(root)/'queue.lock'),timeout=15)

def write(root,value):atomic_json(folder(root)/'queue.json',value)


def prepare(kind,payload,name,priority,memory_gib,resource):
    payload=validate(kind,payload)
    if payload.get('parallel_mode','single')!='single' or len(payload.get('gpu_ids') or [])>1:raise ValueError('The queue currently admits single-device jobs only')
    if resource=='cpu' and payload.get('training_backend')=='unsloth':raise ValueError('Unsloth requires a CUDA queue resource')
    if 'device' in payload:payload['device']='cpu' if resource=='cpu' else 'cuda'
    row={'id':uuid.uuid4().hex,'kind':kind,'payload':payload,'name':name,'priority':priority,'memory_gib':memory_gib,
         'resource':resource,'status':'queued','created_at':time.time(),'run_id':None,'reason':''}
    return row


def enqueue(root,kind,payload,name,priority,memory_gib,resource):
    row=prepare(kind,payload,name,priority,memory_gib,resource)
    enqueue_many(root,[row])
    return row


def enqueue_many(root,rows,*,activate=False):
    with lock(root):
        value=state(root)
        if len(value['entries'])+len(rows)>1000:raise ValueError('Queue history has reached 1,000 entries; archive completed entries first')
        if activate and not value['enabled']:
            if any(r['status'] in {'queued','dispatching','running'} for r in value['entries']):
                raise ValueError('The queue is paused with pending work. Resume it in Queue before starting a pipeline.')
            value['enabled']=True
        value['entries'].extend(rows);write(root,value)


def resources():
    result={'free_ram_gib':psutil.virtual_memory().available/2**30,'gpus':[]}
    try:
        proc=subprocess.run(['nvidia-smi','--query-gpu=index,memory.free,memory.total','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=3)
        if proc.returncode==0:
            for line in proc.stdout.splitlines():
                index,free,total=[float(x.strip()) for x in line.split(',')]
                result['gpus'].append({'id':int(index),'free_gib':free/1024,'total_gib':total/1024})
    except (OSError,ValueError,subprocess.TimeoutExpired):pass
    return result


def admission(root,row):
    for path in (root/'.runs').glob('*/config.json'):
        if processes.is_running(path.parent):return False,'Waiting for an existing Studio worker; the queue runs one task at a time'
    available=resources()
    if row['resource']=='cpu':
        return (available['free_ram_gib']>=row['memory_gib'],'Insufficient currently free RAM')
    gpu_ids=row['payload'].get('gpu_ids') or [row.get('gpu_id',0)]
    if not isinstance(gpu_ids,list) or len(gpu_ids)!=1:return False,'Queue resource admission currently supports one explicitly selected GPU'
    gpu=next((x for x in available['gpus'] if x['id']==gpu_ids[0]),None)
    return (bool(gpu and gpu['free_gib']>=row['memory_gib']),'Selected GPU is unavailable or has insufficient free VRAM')


def tick(root,closing=lambda:False):
    claimed=None
    with lock(root):
        value=state(root);changed=False
        if any(row['status']=='dispatching' for row in value['entries']):return
        for row in value['entries']:
            if row['status']!='running':continue
            run=safe_id(root/'.runs',row['run_id'])
            if processes.is_running(run):return
            metrics=read(run/'metrics.json');status=metrics.get('status','interrupted')
            row.update(status=status if status in ('completed','error','stopped') else 'interrupted',finished_at=time.time(),reason=str(metrics.get('error') or '')[:2000]);changed=True
        if value['enabled'] and not closing():
            candidates=sorted((r for r in value['entries'] if r['status']=='queued'),key=lambda r:(-r['priority'],r['created_at']))
            parents={r['id']:r for r in value['entries']}
            for row in candidates:
                if row.get('depends_on'):
                    from .series import resolve_snapshot
                    try:
                        if not resolve_snapshot(root,row,parents.get(row['depends_on'])):
                            continue
                    except (ValueError,OSError,KeyError) as exc:
                        row.update(status='error',reason=str(exc),finished_at=time.time())
                        changed=True
                        continue
                ready,reason=admission(root,row)
                if ready:
                    row.update(status='dispatching',reason='',started_at=time.time(),cancel_requested=False);claimed=dict(row)
                else:row['reason']=reason
                changed=True
                break
        if changed:write(root,value)
    if claimed is None:return
    # Upstream preflights can take time. Do not hold the queue file lock while dispatching.
    identifier=None;error=None
    try:
        cls,start=adapter(claimed['kind']);gpu_ids=claimed['payload'].get('gpu_ids') or [claimed.get('gpu_id',0)]
        if closing():raise ValueError('Backend is shutting down before dispatch')
        if claimed.get('series_files'):
            from .series import data_snapshot
            paths = {key: info['path'] for key, info in claimed['series_files'].items()}
            if data_snapshot(paths) != claimed['series_files']:
                raise ValueError('Architecture series data changed since submission. Review files and create a new series.')
        with processes.worker_environment({'CUDA_VISIBLE_DEVICES':'' if claimed['resource']=='cpu' else str(gpu_ids[0])}):
            response=start(cls.model_validate(claimed['payload']))
        identifier=response.get('run_id')
        if not isinstance(identifier,str):raise ValueError('Runner did not return an owned run ID')
        safe_id(root/'.runs',identifier)
    except Exception as exc:error=str(getattr(exc,'detail',str(exc)))[:2000]
    with lock(root):
        value=state(root);row=next(r for r in value['entries'] if r['id']==claimed['id'])
        if row.get('cancel_requested') or closing():
            if identifier:processes.stop(root/'.runs'/identifier)
            row.update(status='stopped',run_id=identifier,reason='Stopped during dispatch',finished_at=time.time())
        elif error:row.update(status='error',reason=error,finished_at=time.time())
        else:row.update(status='running',run_id=identifier,reason='')
        write(root,value)


def recover(root):
    with lock(root):
        value=state(root)
        for row in value['entries']:
            if row['status']=='dispatching':row.update(status='interrupted',reason='Backend restarted during dispatch. Inspect run history before retrying to avoid duplicate work.')
        write(root,value)


def start_scheduler(root):
    key=str(root.resolve())
    with _guard:
        if key in _threads and _threads[key].is_alive():return
        event=threading.Event();_closing[key]=event
        try:recover(root)
        except (ValueError,OSError):
            import logging
            logging.getLogger(__name__).exception("Queue recovery failed; queue file preserved, other Studio services remain available")
            return
        def loop():
            while not event.is_set():
                try:tick(root,event.is_set)
                except Exception:
                    # Preserve the queue on disk; the next poll can retry a transient filesystem error.
                    import logging
                    logging.getLogger(__name__).exception('Queue tick failed')
                event.wait(1)
        thread=threading.Thread(target=loop,name='studio-queue',daemon=True);_threads[key]=thread;thread.start()


def stop_scheduler(root):
    key=str(root.resolve());event=_closing.get(key)
    if event:event.set()
    thread=_threads.get(key)
    if thread:thread.join(timeout=2)


def change(root,identifier,operation,priority=None):
    with lock(root):
        value=state(root);row=next((r for r in value['entries'] if r['id']==identifier),None)
        if row is None:raise ValueError('Queue entry not found')
        if operation=='cancel':
            if row['status']=='dispatching':
                row.update(cancel_requested=True,reason='Cancellation requested; any worker created by the pending preflight will be stopped')
                write(root,value);return row
            if row['status']=='running':processes.stop(safe_id(root/'.runs',row['run_id']))
            if row['status'] not in ('queued','running'):raise ValueError('Only queued or running tasks can be stopped')
            row.update(status='stopped',reason='Stopped by user',finished_at=time.time())
        elif operation=='retry':
            if row['status'] not in ('error','stopped','interrupted'):raise ValueError('Only failed/stopped/interrupted entries can be retried')
            if row.get('run_id') and processes.is_running(safe_id(root/'.runs',row['run_id'])):raise ValueError('Previous worker is still running')
            row.update(status='queued',run_id=None,reason='',created_at=time.time())
        elif operation=='priority':
            if row['status']!='queued':raise ValueError('Only queued entries can be reordered')
            row['priority']=priority
        elif operation=='archive':
            if row['status'] in ('queued','running','dispatching'):raise ValueError('Stop the task before archiving its queue entry')
            if any(r.get('depends_on')==identifier for r in value['entries']):
                raise ValueError('Archive dependent tasks first')
            archive=folder(root)/'queue-archive.jsonl'
            with archive.open('a',encoding='utf-8') as handle:handle.write(json.dumps(row,ensure_ascii=False)+'\n')
            value['entries'].remove(row)
        else:raise ValueError('Unknown queue operation')
        write(root,value);return row
