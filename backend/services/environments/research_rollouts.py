"""Bounded direct SDK rollouts. Evaluators are never placed in the policy context."""
import base64
import io
import json
import math
from pathlib import Path
import os
import random
import re
import time
import hashlib
import urllib.request
from PIL import Image
from .transport import NoRedirect
from .research_runtime import add_repo, options


def dump(value):
    return value if isinstance(value,str) else json.dumps(value,ensure_ascii=False,default=str,allow_nan=False)


def json_action(value):
    value=re.sub(r'^```(?:json)?\s*|\s*```$', '', value.strip())
    try:
        action=json.loads(value)
    except ValueError as error:
        raise ValueError('Policy must return one JSON action object') from error
    if not isinstance(action,dict):
        raise ValueError('Policy must return one JSON action object')
    return action


def policy(c, messages, image=None, temperature=0, seed=None):
    """History-aware OpenAI-compatible text/VLM request, with explicit context limits."""
    outgoing=[dict(m) for m in messages]
    if sum(len(dump(m).encode()) for m in outgoing)>240_000:
        raise ValueError('Policy text context exceeds 240 KB; shorten the episode or observations (no silent truncation)')
    if image is not None:
        buffer=io.BytesIO();image.save(buffer,format='PNG');encoded=buffer.getvalue()
        if len(encoded)>8_000_000:
            raise ValueError('Policy screenshot exceeds 8 MB')
        outgoing[-1]={'role':'user','content':[{'type':'text','text':outgoing[-1]['content']},
            {'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(encoded).decode()}}]}
    headers={'Content-Type':'application/json'}
    if os.environ.get('MAH_ENV_POLICY_TOKEN'):
        headers['Authorization']='Bearer '+os.environ['MAH_ENV_POLICY_TOKEN']
    payload={'model':c['policy_model'],'messages':outgoing,'max_tokens':c['policy_tokens'],'temperature':temperature}
    if seed is not None:payload['seed']=seed
    request=urllib.request.Request(c['policy_url'].rstrip('/')+'/chat/completions',data=json.dumps(payload).encode(),headers=headers,method='POST')
    with urllib.request.build_opener(NoRedirect).open(request,timeout=60) as response:
        body=response.read(1_000_001)
    if len(body)>1_000_000:
        raise ValueError('Policy response exceeds 1 MB')
    try:
        choice=json.loads(body)['choices'][0]
        if choice.get('finish_reason')=='length':
            raise ValueError('Policy action hit the token limit; increase policy tokens')
        result=choice['message']['content']
        if not isinstance(result,str) or not result.strip() or len(result)>32000:
            raise ValueError('Expected a nonempty text action of at most 32,000 characters')
        return result
    except (KeyError,IndexError,TypeError) as error:
        raise ValueError('Expected an OpenAI-compatible chat completion') from error


def screenshot(value):
    if isinstance(value,bytes):
        image=Image.open(io.BytesIO(value))
    elif isinstance(value,Image.Image):
        image=value
    else:
        image=Image.fromarray(value)
    if image.width*image.height>16_000_000:
        raise ValueError('Screenshot exceeds 16 megapixels')
    return image.convert('RGB')


def example(messages, response, image=None):
    prompt='\n\n'.join(m['role'].upper()+': '+m['content'] for m in messages)
    result={'prompt':prompt,'response':response,'messages':[{'role':'user','content':prompt},{'role':'assistant','content':response}]}
    if image is not None:
        result['_image']=str(image)
    return result


def finite_score(value):
    if isinstance(value,bool):
        return float(value)
    if not isinstance(value,(int,float)) or not math.isfinite(float(value)):
        raise ValueError('Upstream evaluator must return a finite numeric score')
    return float(value)


def rollouts(c, output, cancelled=lambda:False):
    identifier=c['environment_profile'];opts=options(identifier,c['research_options'])
    add_repo(identifier,c.get('collector_cwd',''))
    from .research_browser import browser
    from .training_runtime import gem_rollouts
    from .harbor_training import rollouts as harbor_rollouts
    from .extra_rollouts import agentevolver,agentdojo,workarena
    runners={'agentevolver':agentevolver,'agentdojo':agentdojo,'workarena':workarena,**{key:harbor_rollouts for key in ('smoldata','termgrade','programgym','automation-envs','harbor-local')},'gem':gem_rollouts,'webarena-infinity':browser,'appworld':appworld,'envscaler':envscaler,'osworld':osworld,'androidworld':androidworld}
    if identifier not in runners:
        raise ValueError('This profile uses an upstream collector, not the SDK rollout adapter')
    deadline=time.monotonic()+c.get('collector_timeout',900)
    original_cancelled=cancelled
    def cancelled():
        if original_cancelled():return True
        if time.monotonic()>deadline:raise ValueError('Research collection exceeded the selected time limit')
        return False
    output=Path(output);raw=output/'rollouts.jsonl';budget=c['max_export_mb']*2**20
    with raw.open('x',encoding='utf-8') as handle:
        for row in runners[identifier](c,opts,output,cancelled):
            meta=row['environment_metadata']
            examples=row.pop('_prepared_examples')
            # Raw trace includes all attempted episodes, including failures filtered from SFT.
            serialized=json.dumps(row,ensure_ascii=False,allow_nan=False)
            if len(serialized.encode())>4_000_000:raise ValueError('Raw episode exceeds 4 MB; reduce the episode steps or observation size')
            handle.write(serialized+'\n');handle.flush()
            if sum(p.stat().st_size for p in output.rglob('*') if p.is_file())>budget:
                raise ValueError('Raw research trajectories and screenshots exceed the export budget')
            if c['keep_winners_only'] and (meta['truncated'] or meta['reward'] is None or meta['reward']<c['min_episode_reward']):
                examples=[]
            yield {**row,'_prepared_examples':examples}


def finish(c, task, episode, messages, examples, score, terminated, extra=None):
    meta={'provider':c['environment_profile'],'task_id':str(task),'episode_id':str(task)+':'+str(c['seed'])+':'+str(episode),
          'reward':score,'terminated':bool(terminated),'truncated':not bool(terminated),
          'model':c['policy_model'],'seed':c['seed']+episode,'verification_scope':'episode_final_state', **(extra or {})}
    for item in examples:
        item['environment_metadata']=meta
    # Group all attempts at a task together, even across different seeds.
    return {'task_id':c['environment_profile']+':'+str(task), 'messages':messages,
            'instruction':messages[1]['content'],
            'steps':[{'observation':item['prompt'],'action':item['response'],**({'image':'screenshots/'+Path(item['_image']).name} if item.get('_image') else {})} for item in examples],
            'environment_metadata':meta, '_prepared_examples':examples}


def appworld(c, opts, output, cancelled):
    from appworld import AppWorld, load_task_ids
    if opts.get('appworld_root'):
        from appworld import update_root
        update_root(str(Path(opts['appworld_root']).expanduser().resolve()))
    task_ids=load_task_ids(opts['split'])
    chosen=task_ids[c.get('source_offset',0):c.get('source_offset',0)+c['limit']]
    if not chosen:
        raise ValueError('No AppWorld tasks at this source offset; download the selected split')
    for episode,task_id in enumerate(chosen):
        if cancelled():break
        world=AppWorld(task_id=task_id,experiment_name=str((output/'appworld').resolve()))
        try:
            system=('Solve the task using AppWorld Python APIs. Reply with exactly one JSON object: '
                    '{"inspect_app":"app_name"} to read API documentation, {"code":"Python code"} to run code, '
                    'or {"done":true} to finish. APIs are available as apis.<app>.<api>(...). Print results to observe them. '
                    'Only use the simulated applications. Supervisor: '+dump(world.task.supervisor)+
                    '\nAvailable applications: '+dump(world.task.app_descriptions))
            messages=[{'role':'system','content':system},{'role':'user','content':str(world.task.instruction)}]
            examples=[];terminated=False
            for _ in range(c['rollout_steps']):
                if cancelled():break
                response=policy(c,messages);action=json_action(response)
                examples.append(example(messages,response));messages.append({'role':'assistant','content':response})
                if action.get('done') is True:
                    terminated=True;break
                if set(action)=={'inspect_app'} and isinstance(action['inspect_app'],str):
                    app=action['inspect_app']
                    if app not in world.task.app_descriptions:
                        observation='Unknown application; choose an application from the provided list.'
                    else:
                        observation=dump(getattr(world.task.api_docs,app))
                elif set(action)=={'code'} and isinstance(action['code'],str):
                    observation=dump(world.execute(action['code']))
                    if world.task_completed():terminated=True
                else:
                    raise ValueError('Use inspect_app, code or done for AppWorld actions')
                messages.append({'role':'user','content':observation})
                if terminated:break
            if cancelled():break
            tracker=world.evaluate()
            score=float(tracker.success)
            yield finish(c,task_id,episode,messages,examples,score,terminated,{'source_split':opts['split']})
        finally:
            world.close()


def envscaler(c, opts, output, cancelled):
    from envscaler_env import EnvScalerNonConvRLEnv
    env=EnvScalerNonConvRLEnv(**{key:value for key,value in opts.items() if value!=''})
    try:
        indices=range(c.get('source_offset',0), min(len(env.task_items),c.get('source_offset',0)+c['limit']))
        for episode,index in enumerate(indices):
            if cancelled():break
            observation,info=env.reset(seed=(c['seed']+episode)%2**32,task_index=index)
            # info['task'] and state snapshots contain reference checklists: never pass them to the model.
            system=('Use the visible tools to solve the task. Return one JSON object with name and arguments. '
                    'Finish with {"name":"chat_with_user","arguments":{"content":"Task Completed"}}.\n'+
                    dump(info.get('env_introduction',''))+'\nTools: '+dump(info['tools']))
            messages=[{'role':'system','content':system},{'role':'user','content':dump(observation)}]
            examples=[];score=None;terminated=False;truncated=False
            for _ in range(c['rollout_steps']):
                if cancelled():break
                response=policy(c,messages);action=json_action(response)
                examples.append(example(messages,response));messages.append({'role':'assistant','content':response})
                observation,reward,terminated,truncated,_=env.step({'content':None,'tool_calls':[{'function':action}]})
                score=finite_score(reward)
                messages.append({'role':'user','content':dump(observation)})
                if terminated or truncated:break
            if cancelled():break
            yield finish(c,env.task_id,episode,messages,examples,score,terminated and not truncated,{'source_split':opts['mode']})
    finally:
        close=getattr(env,'close',None)
        if callable(close):close()


def osworld(c, opts, output, cancelled):
    from desktop_env.desktop_env import DesktopEnv
    path=Path(opts['task_file']).expanduser()
    if path.stat().st_size>8_000_000:raise ValueError('Task JSON exceeds 8 MB')
    tasks=json.loads(path.read_text());tasks=tasks if isinstance(tasks,list) else [tasks]
    if not tasks or any(not isinstance(t,dict) or not t.get('instruction') or not t.get('id') for t in tasks):
        raise ValueError('Expected OSWorld JSON task objects with id and instruction')
    chosen=tasks[c.get('source_offset',0):c.get('source_offset',0)+c['limit']]
    if not opts['path_to_vm'] or not Path(opts['path_to_vm']).expanduser().exists():raise ValueError('Configure an existing path_to_vm; automatic VM downloads are disabled')
    env=DesktopEnv(**{k:v for k,v in opts.items() if k!='task_file' and v!=''},cache_dir=str(output/'osworld-cache'),action_space='pyautogui',headless=True)
    try:
        for episode,task in enumerate(chosen):
            if cancelled():break
            obs=env.reset(task_config=task,seed=(c['seed']+episode)%2**32)
            messages=[{'role':'system','content':'Control the isolated desktop. Return JSON {"code":"pyautogui..."} or {"done":true} or {"fail":true}. Coordinates refer to the original screenshot dimensions. Never access the host computer.'},
                      {'role':'user','content':task['instruction']}]
            examples=[];terminated=False
            for step in range(c['rollout_steps']):
                if cancelled():break
                image=screenshot(obs['screenshot']);image_path=save_image(output,episode,step,image)
                messages[-1]['content']+='\nCurrent screenshot: '+str(image.width)+'x'+str(image.height)
                response=policy(c,messages,image);action=json_action(response)
                examples.append(example(messages,response,image_path));messages.append({'role':'assistant','content':response})
                if action.get('done') is True:code='DONE'
                elif action.get('fail') is True:code='FAIL'
                elif set(action)=={'code'} and isinstance(action['code'],str):code=action['code']
                else:raise ValueError('Expected OSWorld code, done or fail action')
                obs,_,done,_=env.step(code)
                terminated=bool(done) or code in ('DONE','FAIL')
                if terminated:break
                messages.append({'role':'user','content':'Next desktop observation. Previous action executed.'})
            if cancelled():break
            score=finite_score(env.evaluate())
            yield finish(c,task['id'],episode,messages,examples,score,terminated,{'source_split':task.get('split','unspecified'),'source_file':str(path)})
    finally:
        env.close()


def save_image(output, episode, step, image):
    folder=output/'screenshots';folder.mkdir(exist_ok=True)
    path=folder/f'{episode}_{step}.png';image.save(path)
    return path.resolve()


def androidworld(c, opts, output, cancelled):
    from android_world import registry
    from android_world.env import env_launcher
    from android_world.env.json_action import JSONAction
    import shutil
    env=env_launcher.load_and_setup_env(console_port=opts['console_port'],emulator_setup=False,
                                       adb_path=opts['adb_path'] or shutil.which('adb'))
    try:
        task_registry=registry.TaskRegistry()
        tasks=task_registry.get_registry(task_registry.ANDROID_WORLD_FAMILY)
        if opts['task'] not in tasks:raise ValueError('Unknown AndroidWorld task: '+opts['task'])
        task_type=tasks[opts['task']]
        for episode in range(c.get('source_offset',0),c.get('source_offset',0)+c['limit']):
            if cancelled():break
            seed=(c['seed']+episode)%2**32;random.seed(seed)
            import numpy as np
            np.random.seed(seed)
            env.reset(go_home=True);params=task_type.generate_random_params();task=task_type(params)
            initialized=False
            try:
                task.initialize_task(env);initialized=True
                system=('Control the dedicated Android emulator. Return one JSONAction object using action_type. '
                        'Supported actions: click (x,y), long_press (x,y), input_text (text), scroll (direction), '
                        'navigate_back, navigate_home, keyboard_enter, open_app (app_name), wait, '
                        'status (goal_status="complete" or "infeasible"). Use screen coordinates, not UI element indices. '
                        'Coordinates refer to the original screenshot dimensions.')
                messages=[{'role':'system','content':system},{'role':'user','content':str(task.goal)}]
                examples=[];terminated=False
                for step in range(c['rollout_steps']):
                    if cancelled():break
                    state=env.get_state(wait_to_stabilize=True);image=screenshot(state.pixels)
                    image_path=save_image(output,episode,step,image)
                    messages[-1]['content']+='\nCurrent screenshot: '+str(image.width)+'x'+str(image.height)
                    response=policy(c,messages,image);action=json_action(response)
                    if action.get('index') is not None:raise ValueError('AndroidWorld adapter expects coordinate actions; UI indices are not exposed')
                    parsed=JSONAction(**action)
                    examples.append(example(messages,response,image_path));messages.append({'role':'assistant','content':response})
                    if action.get('action_type')=='status':
                        terminated=True;break
                    env.execute_action(parsed)
                    messages.append({'role':'user','content':'Next Android observation. Previous action executed.'})
                if cancelled():break
                score=finite_score(task.is_successful(env))
                task_key=opts['task']+':'+hashlib.sha256(dump(params).encode()).hexdigest()[:20]
                yield finish(c,task_key,episode,messages,examples,score,terminated,
                             {'task_parameters':params,'source_split':'generated','seed_control':'python_numpy'})
            finally:
                teardown=getattr(task,'tear_down',None)
                if initialized and callable(teardown):teardown(env)
    finally:
        env.close()
