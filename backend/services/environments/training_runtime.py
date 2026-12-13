"""GEM rollouts and side-effect-free dependency checks for optional training runtimes."""
import hashlib
import importlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from backend.paths import atomic_json
from .training_profiles import GEM_ENVS, PACKS


def training_options(identifier, value):
    from .research_profiles import profile
    try:
        data=json.loads(value)
    except ValueError as error:
        raise ValueError('Environment options must be a JSON object') from error
    allowed={'env_id'} if identifier=='gem' else {'task_root'} if identifier=='harbor-local' else {'split'}
    if not isinstance(data,dict) or set(data)-allowed:
        raise ValueError('Supported options: '+', '.join(sorted(allowed)))
    opts={**profile(identifier)['options'],**data}
    if any(not isinstance(v,str) or len(v)>2000 or '\x00' in v for v in opts.values()):
        raise ValueError('Environment options must be strings of at most 2000 characters')
    if identifier=='gem' and opts['env_id'] not in GEM_ENVS:
        raise ValueError('Choose a supported GEM environment; custom code/tool wrappers are not enabled')
    if identifier in PACKS and opts['split'] not in PACKS[identifier]['splits']:
        raise ValueError('Choose an approved training split for '+identifier)
    return opts


def probe(c):
    from .research_profiles import profile
    spec=profile(c['environment_profile']);opts=training_options(spec['id'],c.get('research_options','{}'))
    checks=[]
    def check(name,ok,detail):checks.append({'name':name,'ready':bool(ok),'detail':detail})
    try:
        module=importlib.import_module(spec['module'])
        distribution='gem-llm' if spec['id']=='gem' else 'harbor'
        installed=version(distribution)
        check('Import: '+spec['module'],True,installed+' · '+sys.executable)
        if spec['id']=='gem':
            import gem.envs
            env=module.make(opts['env_id'])
            try:env.reset(seed=42)
            finally:
                if callable(getattr(env,'close',None)):env.close()
            check('GEM reset',True,opts['env_id'])
        else:
            from harbor.trial.trial import Trial
            from harbor.models.trial.config import TrialConfig
            from .harbor_agent import StudioTerminalAgent
            check('Harbor adapter version',installed=='0.27.0','Install the tested harbor==0.27.0 runtime')
    except Exception as error:
        check('Runtime import/reset',False,type(error).__name__+': '+str(error)[:600])
    if spec['id']!='gem':
        try:
            result=subprocess.run(['docker','info','--format','{{.ServerVersion}}'],capture_output=True,text=True,timeout=8)
            check('Docker daemon',result.returncode==0,result.stdout.strip() or result.stderr[-500:])
        except (OSError,subprocess.TimeoutExpired) as error:check('Docker daemon',False,str(error)[:500])
        if spec['id']=='harbor-local':
            folder=Path(opts['task_root']).expanduser()
            check('Local task root',bool(opts['task_root']) and folder.is_dir(),'Choose a task directory or a directory containing prepared Harbor tasks')
        else:
            try:importlib.import_module('huggingface_hub');check('Hugging Face task downloads',True,'Selected tasks are resolved and downloaded at collection start')
            except ImportError:check('Hugging Face task downloads',False,'Install huggingface_hub in the Harbor runtime')
    try:
        import PIL
        check('Pillow/export support',True,'Installed')
    except ImportError:check('Pillow/export support',False,'Install Pillow')
    try:
        import psutil
        ram=round(psutil.virtual_memory().available/2**30,2)
    except ImportError:ram=None
    return {'profile':spec['id'],'dependencies_ready':all(row['ready'] for row in checks),'checks':checks,
            'python':sys.executable,'free_disk_gib':round(shutil.disk_usage(Path.cwd()).free/2**30,2),
            'free_ram_gib':ram,'resources':spec['resources'],'setup_note':spec['setup_note'],'live_verified':False,
            'note':'Dependencies checked. Task assets, container launch, model endpoint and verifier still require a real collection. No training/VRAM estimate is implied.'}


def gem_rollouts(c,opts,output,cancelled):
    import gem
    import gem.envs
    from .research_rollouts import policy,example,finish,dump,finite_score
    atomic_json(output/'runtime-source.json',{'provider':'gem','version':version('gem-llm'),'env_id':opts['env_id']})
    env=gem.make(opts['env_id'])
    try:
        for episode in range(c['limit']):
            if cancelled():break
            seed=(c['seed']+c.get('source_offset',0)+episode)%2**32
            observation,_=env.reset(seed=seed)
            initial=dump(observation)
            # Group equal public tasks across seeds; no private reset/step info is exported.
            task=opts['env_id']+':'+hashlib.sha256(initial.encode()).hexdigest()
            messages=[{'role':'system','content':'Solve the interactive task. Follow the action/answer format in each observation.'},
                      {'role':'user','content':initial}]
            examples=[];score=None;terminated=False;truncated=False;rewards=[]
            for step in range(c['rollout_steps']):
                if cancelled():break
                response=policy(c,messages,seed=seed)
                examples.append(example(messages,response));messages.append({'role':'assistant','content':response})
                observation,reward,terminated,truncated,_=env.step(response)
                if type(terminated) is not bool or type(truncated) is not bool:
                    raise ValueError('GEM termination flags must be boolean')
                score=finite_score(reward);rewards.append(score)
                messages.append({'role':'user','content':dump(observation)})
                if terminated or truncated:break
            if cancelled():break
            yield finish(c,task,episode,messages,examples,score,bool(terminated and not truncated),
                         {'env_id':opts['env_id'],'episode_seed':seed,'step_rewards':rewards,
                          'source_split':'procedural','verification_scope':'upstream_terminal_reward'})
    finally:
        if callable(getattr(env,'close',None)):env.close()
