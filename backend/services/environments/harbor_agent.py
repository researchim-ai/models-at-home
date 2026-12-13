"""Studio terminal policy for Harbor. Imported only inside its isolated runtime."""
import asyncio
import json
from harbor.agents.base import BaseAgent
from .research_rollouts import policy,json_action,example


class StudioTerminalAgent(BaseAgent):
    def __init__(self,*args,studio_config,**kwargs):
        self.studio_config=studio_config
        super().__init__(*args,**kwargs)

    @staticmethod
    def name():return 'mah-terminal'

    def version(self):return '1'

    async def setup(self,environment):pass

    async def run(self,instruction,environment,context):
        c=self.studio_config
        messages=[{'role':'system','content':'Complete the task in a Linux container. Return one JSON object: {"command":"shell command"} or {"done":true}. Commands run in separate shells: use explicit paths or cd in each command. The evaluator runs only after you finish. Do not guess success.'},
                  {'role':'user','content':instruction}]
        trace={'messages':messages,'examples':[],'done':False}
        path=self.logs_dir/'mah-trace.json'
        def save():path.write_text(json.dumps(trace,ensure_ascii=False,allow_nan=False))
        save()
        try:
            for step in range(c['rollout_steps']):
                response=await asyncio.to_thread(policy,c,messages,seed=c['seed'])
                action=json_action(response)
                trace['examples'].append(example(messages,response))
                messages.append({'role':'assistant','content':response});save()
                if action=={'done':True}:
                    trace['done']=True;break
                if set(action)!={'command'} or not isinstance(action['command'],str) or not action['command'].strip():
                    raise ValueError('Terminal policy must return command or done JSON')
                result=await environment.exec(action['command'],timeout_sec=30)
                observation=json.dumps({'stdout':result.stdout,'stderr':result.stderr,'exit_code':result.return_code},ensure_ascii=False)
                if len(observation.encode())>64000:raise ValueError('Terminal observation exceeds 64 KB; request smaller command output')
                messages.append({'role':'user','content':observation});save()
        finally:
            save()
