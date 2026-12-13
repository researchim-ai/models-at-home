"""Generate bounded one-shot model candidates from owned task pools, optionally scoring answers."""
import json
from pathlib import Path
import time
from PIL import Image
from .agent_data import pair
from .library import records
from .research_rollouts import policy
from .rl_verify import score


def rows(c,output,cancelled=lambda:False):
    output=Path(output);raw=output/'rollouts.jsonl';deadline=time.monotonic()+c['collector_timeout']
    with raw.open('x',encoding='utf-8') as handle:
        scanned=0
        for index,task in records(Path(c['task_source_file'])):
            if index<c.get('source_offset',0):continue
            if scanned>=c['limit'] or cancelled():break
            scanned+=1
            meta=task.get('task_metadata') or {}
            if not meta.get('native_candidates',True):raise ValueError('This task contains only environment IDs. Use the installed collector with its environment server to obtain observations/trajectories.')
            if c['rl_generation_mode']=='verified' and not meta.get('native_verifier',False):raise ValueError('Task needs an external verifier. Choose unscored candidates or an installed environment collector.')
            messages=task.get('messages') or [{'role':'user','content':task['prompt']}]
            if any(m.get('role') not in ('user','system','developer') or not isinstance(m.get('content'),str) for m in messages):raise ValueError('Task messages must be public text instructions only')
            # The private task_spec (answers, tests, checkers, expected state) is not sent to the policy.
            visible=[{'role':'system','content':'Solve the task. For answer-based tasks, put only your final answer inside <answer>...</answer> or return a JSON object with an answer key. For code/agent candidates, propose the requested answer; no external tools or environment are connected in this generation mode.'},*messages]
            image=None;path=task.get('image')
            if path:
                path=Path(path).resolve()
                root=Path(c['task_source_file']).resolve().parent
                if not path.is_relative_to(root) or not path.is_file():raise ValueError('RL task image must be owned by the selected task pool; re-merge assets before collection')
                with Image.open(path) as original:
                    if original.width*original.height>16_000_000:raise ValueError('RL task image exceeds 16 megapixels')
                    image=original.convert('RGB')
            if (image is not None)!=(c['target']=='vlm'):raise ValueError('Generate text and visual pools separately; select the matching output modality')
            examples=[];outcomes=[]
            for candidate in range(c['rl_candidates_per_task']):
                if cancelled():break
                if time.monotonic()>deadline:raise ValueError('RL data generation exceeded the selected time limit')
                response=policy(c,visible,image,temperature=c['rl_temperature'],seed=(c['seed']+index*c['rl_candidates_per_task']+candidate)%2**32)
                reward,method=score(task,response)
                if c['rl_generation_mode']=='verified' and reward is None:raise ValueError('Native verifier cannot score this task; use an external verifier or candidate mode')
                trace={'provider':'rl-task-pool','source_run':c['task_source_run'],'task_id':task.get('task_id'),'candidate':candidate,'reward':reward,'reward_method':method,'reward_scope':'one_shot_answer_check','model':c['policy_model'],'environment_executed':False,'symbolic_equivalence_proved':False}
                record={'task_id':task.get('task_id'),'messages':visible+[{'role':'assistant','content':response}],'environment_metadata':trace}
                handle.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n');handle.flush()
                if raw.stat().st_size>c['max_export_mb']*2**20:raise ValueError('Raw RL candidates exceed export budget')
                outcomes.append(trace)
                if c['keep_winners_only'] and (reward is None or reward<c['min_episode_reward']):continue
                # Preserve all public system/task instructions in the training prompt too.
                item=pair('\n\n'.join(m['role'].upper()+': '+m['content'] for m in visible),response,c.get('trace_mode','preserve'))
                item['trace_metadata']=trace
                if image is not None:item['_image']=image.copy()
                examples.append(item)
            yield {'task_id':task.get('source_group',task.get('task_id',str(index))),'_prepared_examples':examples,'candidate_outcomes':outcomes}
