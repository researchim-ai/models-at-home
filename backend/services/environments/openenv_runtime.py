"""OpenEnv 0.15 generic client: schema discovery, bounded policy actions and rollouts."""
from contextlib import contextmanager,nullcontext
import json
import math
import os
from pathlib import Path
import socket
import threading
import time
import urllib.request
from .transport import NoRedirect
from .interactive import model_action


def action_schema(url,use_token=True):
    req=urllib.request.Request(url.rstrip('/')+'/schema',headers={'Accept':'application/json'})
    token=os.environ.get('MAH_OPENENV_TOKEN') if use_token else None
    if token:req.add_header('Authorization','Bearer '+token)
    with urllib.request.build_opener(NoRedirect).open(req,timeout=10) as response:raw=response.read(1_000_001)
    if len(raw)>1_000_000:raise ValueError('OpenEnv schema exceeds 1 MB')
    schema=json.loads(raw).get('action')
    if not isinstance(schema,dict):raise ValueError('Expected OpenEnv /schema with an action object')
    return schema


@contextmanager
def demo_server():
    """An actual OpenEnv server; deliberately tiny teaching task, not an expert agent."""
    import uvicorn
    from openenv.core.env_server import create_app,Environment,Action,Observation,State
    class Answer(Action):answer:int
    class VisibleTask(Observation):
        instruction:str
        a:int
        b:int
    class Demo(Environment):
        def reset(self,seed=None,**kwargs):
            self.a=int(seed or 0)%17;self.b=7;self.n=0
            return VisibleTask(instruction='Return the sum of the two visible integers as JSON with an answer field.',a=self.a,b=self.b)
        def step(self,action,**kwargs):
            self.n+=1
            return VisibleTask(instruction='Task finished.',a=self.a,b=self.b,done=True,reward=int(action.answer==self.a+self.b))
        @property
        def state(self):return State(step_count=getattr(self,'n',0))
    app=create_app(Demo,Answer,VisibleTask,env_name='studio_teaching',max_concurrent_envs=1)
    sock=socket.socket();sock.bind(('127.0.0.1',0));sock.listen(128)
    server=uvicorn.Server(uvicorn.Config(app,log_level='error'));thread=threading.Thread(target=lambda:server.run(sockets=[sock]),daemon=True);thread.start()
    try:
        deadline=time.monotonic()+15
        while not server.started:
            if not thread.is_alive() or time.monotonic()>deadline:raise ValueError('OpenEnv demo server did not start')
            time.sleep(.05)
        yield 'http://127.0.0.1:'+str(sock.getsockname()[1])
    finally:server.should_exit=True;thread.join(5);sock.close()


@contextmanager
def endpoint(c,output,cancelled=lambda:False):
    if c.get('openenv_docker'):
        from .docker_openenv import server
        with server(c,output,cancelled) as url:yield url,None
    elif c.get('openenv_demo'):
        with demo_server() as url:yield url,None
    else:yield c['environment_url'],None


def rollouts(c,output,cancelled=lambda:False):
    try:
        from openenv.core.generic_client import GenericEnvClient
        from jsonschema import validate
    except ImportError as error:raise ValueError('OpenEnv runtime missing. Use Install OpenEnv runtime in the Studio.') from error
    options=json.loads(c.get('environment_reset','{}'))
    with endpoint(c,output,cancelled) as (url,shared),(Path(output)/'rollouts.jsonl').open('x',encoding='utf-8') as raw:
        schema=action_schema(url,use_token=not c.get('openenv_demo') and not c.get('openenv_docker'));headers={}
        if os.environ.get('MAH_OPENENV_TOKEN') and not c.get('openenv_demo') and not c.get('openenv_docker'):headers['Authorization']='Bearer '+os.environ['MAH_OPENENV_TOKEN']
        for episode in range(c['limit']):
            if cancelled():break
            messages=[];steps=[];reward=0.;done=False
            with (nullcontext(shared) if shared else GenericEnvClient(base_url=url,connect_timeout_s=10,message_timeout_s=30,max_message_size_mb=2,headers=headers,mode='simulation').sync()) as env:
                result=env.reset(**{**options,'seed':(c['seed']+episode)%2**32})
                done=bool(result.done);tools=[]
                if 'tool_name' in schema.get('properties',{}):
                    discovery=env.step({'type':'list_tools'})
                    tools=discovery.observation.get('tools',[])
                    if not isinstance(tools,list) or not tools:raise ValueError('MCP-style environment did not publish its available tools')
                for turn in range(c['rollout_steps']):
                    if cancelled() or done:break
                    visible=json.dumps(result.observation,ensure_ascii=False,allow_nan=False)
                    prompt=c['environment_instruction']+'\nAction JSON schema:\n'+json.dumps(schema)+('\nAvailable tools (JSON):\n'+json.dumps(tools,ensure_ascii=False) if tools else '')+'\nVisible observation:\n'+visible
                    if c.get('openenv_demo') and c['policy_mode']=='baseline':action={'answer':result.observation['a']+result.observation['b']}
                    else:
                        response=model_action(c,'Previous visible interaction:\n'+json.dumps(messages,ensure_ascii=False)+'\nCurrent task:\n'+prompt,system='Act in the environment using only the visible observation. Return one JSON object matching the action schema, without markdown or commentary.')
                        try:action=json.loads(response)
                        except json.JSONDecodeError as error:raise ValueError('Policy must return a complete JSON action without markdown fences') from error
                    validate(action,schema)
                    if tools:
                        tool=next((item for item in tools if item.get('name')==action.get('tool_name')),None)
                        if tool is None:raise ValueError('Policy selected a tool that was not discovered')
                        parameters=tool.get('input_schema',tool.get('inputSchema',tool.get('parameters')))
                        if not isinstance(parameters,dict):raise ValueError('Discovered tool is missing its argument schema')
                        validate(action.get('arguments',{}),parameters)
                    next_result=env.step(action);value=next_result.reward
                    if value is not None:
                        if type(value) not in (int,float,bool) or not math.isfinite(float(value)):raise ValueError('Non-finite environment reward')
                        reward+=float(value)
                    messages.extend([{'role':'user','content':prompt},{'role':'assistant','content':json.dumps(action,ensure_ascii=False,allow_nan=False)}])
                    steps.append({'observation':result.observation,'action':action,'reward':value,'next_observation':next_result.observation,'done':bool(next_result.done)})
                    result=next_result;done=bool(result.done)
            identity=c.get('environment_repo') if c.get('openenv_docker') else 'demo' if c.get('openenv_demo') else c['environment_url']
            identifier=f"openenv:{identity}:{c.get('environment_reset','{}')}:{c['seed']}:{episode}"
            meta={'provider':'openenv','profile':c.get('environment_profile','custom'),'episode_id':identifier,'reward':reward,'terminated':done,'truncated':not done,'turns':len(steps),'policy':c['policy_mode'],'model':c['policy_model'] if c['policy_mode']=='model' else None,'schema_validated':True,'container_repo':c.get('environment_repo') if c.get('openenv_docker') else None,'container_image_digest':c.get('_container_image_digest')}
            line=json.dumps({'episode_id':identifier,'steps':steps,'tools':tools,'messages':messages,'environment_metadata':meta},ensure_ascii=False,allow_nan=False)+'\n'
            if len(line.encode())>8_000_000:raise ValueError('OpenEnv episode exceeds 8 MB')
            if raw.tell()+len(line.encode())>c['max_export_mb']*2**20:raise ValueError('Raw rollouts exceed selected export budget')
            raw.write(line);raw.flush()
            keep=messages and (not c['keep_winners_only'] or done and reward>=c['min_episode_reward'])
            yield {'episode_id':identifier,'trajectories':[{'messages':messages,'environment_metadata':meta}] if keep else []}
