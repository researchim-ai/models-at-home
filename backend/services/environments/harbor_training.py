"""Resolve selected training assets and run Harbor's original container/verifier lifecycle."""
import asyncio
import hashlib
import json
import os
from pathlib import Path,PurePosixPath
import shutil
import subprocess
import time
from backend.paths import atomic_json
from .training_profiles import PACKS


def relative(value):
    if not isinstance(value,str) or '\\' in value or not value or value.startswith('/') or any(p in ('..','.') for p in value.split('/')):
        raise ValueError('Task asset path must be a relative repository path')
    return value


def selected(c,api,revision,download):
    """Read only the upstream training manifest. Never mix held-out tasks into train."""
    identifier=c['environment_profile'];split=json.loads(c['research_options']).get('split',PACKS[identifier]['splits'][0])
    if split not in PACKS[identifier]['splits']:raise ValueError('Unsupported training split')
    repo=PACKS[identifier]['repo']
    if identifier=='smoldata':
        registry=json.loads(Path(download('registry.json')).read_text())
        rows=[{'path':relative(row['path']),'group':row['path'].rsplit('_qa_',1)[0]} for pack in registry for row in pack['tasks']]
    elif identifier=='termgrade':
        rows=[{'path':'environments/'+relative(row['task']),'group':row['task']} for line in Path(download('tasks.jsonl')).read_text().splitlines()
              if line.strip() for row in [json.loads(line)] if row['split']==split and row.get('oracle_verified') and row.get('gradable')]
    elif identifier=='automation-envs':
        rows=[]
        for line in Path(download('splits/'+split+'.jsonl')).read_text().splitlines():
            if not line.strip():continue
            row=json.loads(line)
            if row.get('exclude_from_training') or row.get('quality_good') is False:continue
            rows.append({'path':relative(row['task_path']),'group':str(row.get('source_group') or row.get('workflow_family') or row['task_id'])})
    else:
        rows=[{'path':relative(item.path),'group':item.path} for item in api.list_repo_tree(repo,repo_type='dataset',revision=revision)
              if type(item).__name__=='RepoFolder']
    rows=sorted(rows,key=lambda row:row['path'])
    if len({row['path'] for row in rows})!=len(rows):raise ValueError('Duplicate task paths in upstream manifest')
    chosen=rows[c.get('source_offset',0):c.get('source_offset',0)+c['limit']]
    if not chosen:raise ValueError('No training tasks at this source offset')
    return chosen,split


def run_process(argv,c,cancelled):
    child=subprocess.Popen(argv)
    try:
        deadline=time.monotonic()+c.get('collector_timeout',900)
        while child.poll() is None:
            if cancelled():raise InterruptedError('Collection stopped')
            if time.monotonic()>deadline:raise ValueError('Asset preparation exceeded collection time limit')
            time.sleep(.2)
        if child.returncode:raise ValueError('Task asset preparation failed; see environment logs')
    finally:
        if child.poll() is None:
            child.terminate()
            try:child.wait(timeout=5)
            except subprocess.TimeoutExpired:child.kill();child.wait(timeout=5)


def assets(c,output,cancelled):
    identifier=c['environment_profile']
    if identifier=='harbor-local':
        root=Path(json.loads(c['research_options'])['task_root']).expanduser().resolve()
        if not root.is_dir():raise ValueError('Local task root is missing')
        folders=[root] if (root/'task.toml').is_file() else sorted(p.parent for p in root.glob('*/task.toml'))
        folders=folders[c.get('source_offset',0):c.get('source_offset',0)+c['limit']]
        if not folders:raise ValueError('No local Harbor tasks at this offset')
        source={'provider':identifier,'split':'local_custom','tasks':[]}
        for folder in folders:
            digest=hashlib.sha256()
            for file in sorted(folder.rglob('*')):
                if file.is_symlink():raise ValueError('Local task assets must not contain symlinks')
                if file.is_file():
                    if file.stat().st_size>512*2**20:raise ValueError('Local task asset exceeds 512 MB')
                    digest.update(str(file.relative_to(folder)).encode());digest.update(file.read_bytes())
            source['tasks'].append({'path':str(folder),'group':folder.name,'checksum':digest.hexdigest()})
        atomic_json(output/'runtime-source.json',source)
        return [(p,source['tasks'][i]['checksum']) for i,p in enumerate(folders)],source
    from huggingface_hub import HfApi,hf_hub_download
    pack=PACKS[identifier];api=HfApi()
    revision=api.dataset_info(pack['repo'],revision=c.get('source_revision') or pack['revision']).sha
    # Cache task inputs outside the exported dataset; its budget covers trajectories/artifacts.
    cache=output.parents[2]/'environment-assets'/identifier/revision
    cache.mkdir(parents=True,exist_ok=True)
    def download(name):
        if cancelled():raise InterruptedError('Collection stopped')
        return hf_hub_download(pack['repo'],relative(name),repo_type='dataset',revision=revision,local_dir=cache)
    chosen,split=selected(c,api,revision,download)
    downloaded=0
    def directory(prefix):
        nonlocal downloaded
        for item in api.list_repo_tree(pack['repo'],path_in_repo=prefix,repo_type='dataset',revision=revision,recursive=True):
            if type(item).__name__!='RepoFile':continue
            downloaded+=item.size
            if downloaded>512*2**20:raise ValueError('Selected task assets exceed 512 MB; reduce the number of tasks')
            download(item.path)
    if identifier=='termgrade':
        check=subprocess.run(['docker','image','inspect','dsbase-venv312:local'],capture_output=True,timeout=15)
        if check.returncode:
            directory('base_image')
            print('Building the published TermGrade base image',flush=True)
            run_process(['docker','build','-t','dsbase-venv312:local',str(cache/'base_image')],c,cancelled)
    for row in chosen:
        directory(row['path'])
        folder=cache/row['path']
        if identifier=='termgrade' and not (folder/'task.toml').exists():
            (folder/'task.toml').write_text('version = "1.0"\n[agent]\ntimeout_sec = 300\n[verifier]\ntimeout_sec = 300\n[environment]\nbuild_timeout_sec = 600\n')
        if 'HF_TOKEN' in (folder/'task.toml').read_text():
            raise ValueError('Task forwards HF_TOKEN; select the corrected SmolData v1.1 release')
    source={'provider':identifier,'repo':pack['repo'],'revision':revision,'split':split,'tasks':chosen}
    atomic_json(output/'runtime-source.json',source)
    return [(cache/row['path'],row['group']) for row in chosen],source


async def execute(config,cancelled,budget,raw):
    from harbor.trial.trial import Trial
    async def operation():
        trial=await Trial.create(config)
        return await trial.run()
    task=asyncio.create_task(operation())
    try:
        while not task.done():
            if cancelled():
                task.cancel()
                break
            size=sum(p.stat().st_size for p in raw.rglob('*') if p.is_file() and not p.is_symlink())
            if size>budget:raise ValueError('Harbor artifacts exceed the export budget')
            await asyncio.sleep(.2)
        return await task
    finally:
        if not task.done():
            task.cancel()
            try:await task
            except asyncio.CancelledError:pass


def reward(result):
    from .research_rollouts import finite_score
    if not result.reward_valid or result.verifier_result is None:return None
    scores=result.verifier_result.rewards or {}
    if set(scores)!={'reward'}:
        raise ValueError('Expected one Harbor reward value; multi-metric verifiers need an explicit scoring adapter')
    return finite_score(scores['reward'])


def rollouts(c,opts,output,cancelled):
    from harbor.models.trial.config import TrialConfig
    from .research_rollouts import finish
    folders,source=assets(c,output,cancelled)
    raw=output/'collector-output';raw.mkdir(exist_ok=True)
    for episode,(folder,group) in enumerate(folders):
        if cancelled():break
        for required in ('instruction.md','task.toml','environment','tests'):
            if not (folder/required).exists():raise ValueError('Task is missing '+required+': '+str(folder))
        name='mah-'+hashlib.sha256((str(output)+str(episode)).encode()).hexdigest()[:18]
        config=TrialConfig.model_validate({'task':{'path':str(folder)},'trial_name':name,'trials_dir':str(raw),
            'agent':{'import_path':'backend.services.environments.harbor_agent:StudioTerminalAgent',
                     'model_name':c['policy_model'],'skip_model_parsing':True,
                     'override_timeout_sec':c.get('collector_timeout',900),
                     'kwargs':{'studio_config':{k:c[k] for k in ('policy_url','policy_model','policy_tokens','rollout_steps','seed')}}},
            'environment':{'type':'docker','delete':True,'override_cpus':c.get('environment_cpus',2),
                           'override_memory_mb':c.get('environment_memory_gb',4)*1024}})
        try:result=asyncio.run(execute(config,cancelled,c['max_export_mb']*2**20,raw))
        except asyncio.CancelledError:return
        trace=raw/name/'agent/mah-trace.json'
        if trace.is_file():
            value=json.loads(trace.read_text());messages=value['messages'];examples=value['examples']
        else:
            value={'done':False};messages=[{'role':'system','content':'Harbor terminal task'},
                                         {'role':'user','content':(folder/'instruction.md').read_text()}];examples=[]
        score=reward(result)
        error=result.exception_info.model_dump(mode='json') if result.exception_info else None
        print('Harbor task '+folder.name+': reward='+str(score)+(' · runtime error' if error else ''),flush=True)
        yield finish(c,group,episode,messages,examples,score,bool(value['done'] and score is not None and not error),
                     {'source_split':source['split'],'upstream_revision':source.get('revision'),
                      'task_path':str(folder),'runtime_error':error,'verification_scope':'harbor_task_verifier',
                      'harness':'mah-terminal-v1','reward_valid':result.reward_valid})
