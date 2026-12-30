"""Runs only pinned official SDKs. Never executes candidate commands on the host."""
import argparse,asyncio,json,os,signal,sys,time,hashlib
from pathlib import Path
from backend.paths import atomic_json
from backend.services.benchmarking.traces import Writer
from .runtime import SPECS,source,command
from .requirements import subset, terminal_ids

stopped=False

class RedactedStream:
 def __init__(self,stream):self.stream=stream
 def write(self,text):
  import re
  text=re.sub(r'(?i)(API key:\s*)\S+',r'\1[redacted]',clean(str(text)))
  return self.stream.write(text)
 def flush(self):return self.stream.flush()
 def __getattr__(self,name):return getattr(self.stream,name)

def clean(value):
 if hasattr(value,'model_dump'):value=value.model_dump(mode='json')
 if isinstance(value,dict):return {k:clean(v) for k,v in value.items() if k.lower() not in ('api_key','authorization','access_token') and not k.lower().endswith('_api_key')}
 if isinstance(value,(tuple,list)):return [clean(v) for v in value]
 if isinstance(value,str):
  for key in ('MAH_AGENT_POLICY_TOKEN','MAH_AGENT_USER_TOKEN','ARC_API_KEY'):
   secret=os.getenv(key)
   if secret:value=value.replace(secret,'[redacted]')
 return value

def event(writer,c,kind,**data):writer.write(clean({'event':kind,'benchmark':c['benchmark'],'task':c['benchmark'],'timestamp':time.time(),'doc_id':None,**data}));writer.flush()

def harvest(raw,writer,c,seen):
 for path in raw.rglob('*.json'):
  if path.is_symlink() or path.stat().st_size>4*2**20:continue
  if not ('trajectory' in path.name or path.name=='result.json' or path.name=='results.json'):continue
  stamp=(path.stat().st_mtime_ns,path.stat().st_size)
  if seen.get(str(path))==stamp:continue
  try:data=json.loads(path.read_text())
  except (ValueError,OSError):continue
  seen[str(path)]=stamp
  # Official trajectories are read only after the harness wrote them; they are
  # never turned into model input or silently passed to the training library.
  event(writer,c,'agent_step' if 'trajectory' in path.name else 'trial',doc_id=path.parent.name,sample={'artifact':str(path.relative_to(raw)),'data':data})

def manifests(raw):
 result={}
 for path in raw.glob('*/*.json'):
  if path.name not in ('config.json','lock.json') or path.is_symlink() or path.stat().st_size>8*2**20:continue
  try:result[str(path.relative_to(raw))]=clean(json.loads(path.read_text()))
  except (ValueError,OSError):pass
 return result

def trial_rows(raw):
 rows=[]
 for path in raw.glob('*/result.json'):
  try:r=json.loads(path.read_text())
  except (ValueError,OSError):continue
  if not r.get('task_name'):continue
  error=r.get('exception_info');rewards=(r.get('verifier_result') or {}).get('rewards') or {};reward=rewards.get('reward')
  valid=isinstance(reward,(float,int)) and not isinstance(reward,bool) and 0<=reward<=1 and not error and r.get('reward_valid',True)
  rows.append({'task_id':r['task_name'],'reward':reward if valid else None,'infrastructure_error':clean(error) if error else None,'valid':valid})
 return rows

def checked_regrade(agent_rows, replay_rows):
    agents = {row['task_id']:row for row in agent_rows}
    if (len(agents) != len(agent_rows) or len(agents) != len(replay_rows)
            or set(agents) != {row['task_id'] for row in replay_rows}):
        raise ValueError('Agent and regrade task sets differ; score is not authoritative')
    results = []
    for row in replay_rows:
        original = agents[row['task_id']]
        if not original['valid'] and original.get('infrastructure_error'):
            row = {**row, 'valid':False, 'reward':None,
                   'infrastructure_error':{'agent':original['infrastructure_error']}}
        results.append(row)
    return results


async def harbor_run(c,out,writer):
 from harbor.job import Job
 from harbor.models.job.config import JobConfig
 raw=out/'harness';raw.mkdir(exist_ok=True);seen={}
 env={'OPENAI_API_BASE':c['policy_url'],'OPENAI_API_KEY':os.getenv('MAH_AGENT_POLICY_TOKEN','local-no-key')}
 os.environ.update(env)
 if c['benchmark']=='terminal_bench_41':
  dataset={'name':'terminal-bench/terminal-bench','version':SPECS[c['benchmark']]['version'],'task_names':terminal_ids(c)}
 agent={'name':'terminus-2','model_name':'openai/'+c['policy_model'],'base_url':c['policy_url'],'kwargs':{'max_turns':c['max_steps']},'override_timeout_sec':c['task_timeout_seconds']}
 if c['benchmark']=='swe_pro_v2':
  src=source(c['workspace_root'],'swe');sys.path.insert(0,str(src/'v2/tooling'))
  dataset={'path':str(src/'v2/tasks'),'n_tasks':c['limit'],'task_names':c['task_ids'] or None}
  if c['swe_subset']=='hard51':
   allowed=(src/'v2/hard51_ids.txt').read_text().splitlines()
   if c['task_ids'] and not set(c['task_ids'])<=set(allowed):raise ValueError('Selected task is outside HARD-51')
   dataset['task_names']=c['task_ids'] or allowed
  agent={'import_path':'host_mini_swe:HostMiniSweAgent','model_name':'openai/'+c['policy_model'],'skip_model_parsing':True,'override_timeout_sec':c['task_timeout_seconds'],
         'kwargs':{'config_file':str(src/'v2/tooling/configs/mini_toolcall.yaml'),'step_limit':c['max_steps'],'cost_limit':0}}
 config={'job_name':'agent','jobs_dir':str(raw),'n_attempts':1,'datasets':[dataset],'agents':[agent],
  'verifier':{'override_timeout_sec':c['task_timeout_seconds']},'environment':{'type':'docker','delete':True,'override_cpus':c['cpus'],'override_memory_mb':c['memory_gib']*1024},'orchestrator':{'type':'local','n_concurrent_trials':1}}
 async def phase(value):
  job=await Job.create(JobConfig.model_validate(value));task=asyncio.create_task(job.run())
  try:
   while not task.done():
    if stopped:task.cancel()
    harvest(raw,writer,c,seen);await asyncio.sleep(.5)
   result=await task;harvest(raw,writer,c,seen);return result
  finally:
   if not task.done():
    task.cancel()
    try:await task
    except asyncio.CancelledError:pass
 event(writer,c,'trial',sample={'phase':'agent','dataset':dataset,'scaffold':agent.get('name') or agent.get('import_path')})
 await phase(config)
 agent_rows=trial_rows(raw/'agent');rows=agent_rows
 if c['benchmark']=='swe_pro_v2':
  config.update(job_name='regrade',agents=[{'import_path':'patch_replay:PatchReplayAgent','model_name':'replay','skip_model_parsing':True,'kwargs':{'source_job':str(raw/'agent')}}])
  event(writer,c,'trial',sample={'phase':'fresh_sandbox_regrade'})
  await phase(config);rows=trial_rows(raw/'regrade')
  rows=checked_regrade(agent_rows,rows)
 elif sorted(r['task_id'] for r in rows)!=sorted(dataset['task_names']):
  raise ValueError('Terminal-Bench trial results differ from the tasks selected at preflight')
 if not rows:raise ValueError('Official Harbor harness wrote no trial results')
 valid=[r['reward'] for r in rows if r['valid']]
 return {'harness_manifests':manifests(raw),'official_stats':clean(json.loads((raw/('regrade' if c['benchmark']=='swe_pro_v2' else 'agent')/'result.json').read_text())).get('stats',{}),'protocol':'Harbor terminus-2' if c['benchmark']=='terminal_bench_41' else 'SWE Pro V2 official HostMiniSwe + fresh PatchReplay','trials':rows,'agent_trials':agent_rows,'metrics':{'trials':len(rows),'valid_trials':len(valid),'infrastructure_errors':len(rows)-len(valid),'resolution_rate':sum(valid)/len(valid) if valid else None},'partial':subset(c) or len(valid)!=len(rows),'cost_note':'Native harness cost may be zero when local model pricing is unavailable; that is not a measured zero compute cost.','score_note':'Infrastructure failures are unscored. Resolution rate denominator is valid trials; do not compare partial or changed budgets with the official leaderboard.'}

def tau_run(c,out,writer):
 from .runtime import TAU_SHA
 src=source(c['workspace_root'],'tau');raw=out/'harness';raw.mkdir(exist_ok=True)
 env={**os.environ,'TAU2_DATA_DIR':str(src/'data'),'OPENAI_API_BASE':c['policy_url'],'OPENAI_API_KEY':os.getenv('MAH_AGENT_POLICY_TOKEN','local-no-key')}
 # Endpoint-specific arguments keep the simulated user from silently using a
 # default hosted frontier model. Tokens stay in the inherited environment.
 args=[sys.executable,'-m','tau2.cli','run','--benchmark','text','--agent-llm','openai/'+c['policy_model'],'--agent-llm-args',json.dumps({'api_base':c['policy_url'],'max_tokens':c['policy_tokens']}),'--user-llm','openai/'+c['user_model'],'--user-llm-args',json.dumps({'api_base':c['user_url'],'max_tokens':c['policy_tokens']}),'--num-trials','1','--max-concurrency','1','--max-steps',str(c['max_steps']),'--timeout',str(c['task_timeout_seconds']),'--seed',str(c['seed']),'--save-to',str(raw)]
 if c['language']!='all':args+=['--language',c['language']]
 if c['tau_domain']!='all':args+=['--domain',c['tau_domain']]
 if c['limit'] is not None:args+=['--num-tasks',str(c['limit'])]
 if c['task_ids']:
  if c['tau_domain']=='all':raise ValueError('Task IDs require one tau domain')
  args+=['--task-ids',*c['task_ids']]
 os.environ.update(env)
 import litellm,threading
 # Credentials are injected at the request boundary, not serialized into the
 # official manifest/model arguments or passed through process argv.
 def key(kwargs):
  user=kwargs.get('api_base')==c['user_url'] and kwargs.get('model')=='openai/'+c['user_model']
  return os.getenv('MAH_AGENT_USER_TOKEN' if user else 'MAH_AGENT_POLICY_TOKEN') or os.getenv('MAH_AGENT_POLICY_TOKEN') or 'local-no-key'
 original=litellm.completion;original_async=litellm.acompletion
 def completion(*a,**kw):
  if stopped:raise InterruptedError('Stopped by user')
  kw['api_key']=key(kw);return original(*a,**kw)
 async def acompletion(*a,**kw):
  if stopped:raise InterruptedError('Stopped by user')
  kw['api_key']=key(kw);return await original_async(*a,**kw)
 litellm.completion=completion;litellm.acompletion=acompletion
 from tau2.cli import main as tau_main
 seen={};finished=threading.Event()
 def observe():
  while not finished.wait(1):harvest(raw,writer,c,seen)
 observer=threading.Thread(target=observe,daemon=True);observer.start()
 argv=sys.argv;sys.argv=['tau2',*args[3:]]
 try:tau_main()
 finally:
  finished.set();observer.join(3);sys.argv=argv;litellm.completion=original;litellm.acompletion=original_async
 harvest(raw,writer,c,seen)
 from tau2.data_model.simulation import Results
 paths=list(raw.rglob('results.json'))
 if not paths:raise ValueError('Official tau harness produced no Results artifact')
 rows=[];official_info=[]
 for path in paths:
  results=Results.load(path);official_info.append(clean(results.info))
  for sim in results.simulations:
   value=clean(sim);reward=(value.get('reward_info') or {}).get('reward');rows.append({'task_id':value.get('task_id'),'reward':reward,'termination_reason':value.get('termination_reason')})
   event(writer,c,'graded',doc_id=value.get('task_id'),sample=value,outcome='pass' if reward==1 else 'fail' if reward is not None else 'error')
 if not rows:raise ValueError('Official tau results contain no simulations')
 valid=[r['reward'] for r in rows if isinstance(r['reward'],(int,float))]
 return {'official_info':official_info,'protocol':'tau-bench 2.0 frozen text manifest','source_commit':TAU_SHA,'trials':rows,'metrics':{'trials':len(rows),'valid_trials':len(valid),'mean_reward':sum(valid)/len(valid) if valid else None},'partial':subset(c) or len(valid)!=len(rows),'score_note':'One trial per task, not pass^k; separate agent and simulated-user models are recorded. Voice is not evaluated.'}

def arc_run(c,out,writer):
 import arc_agi
 from arcengine import GameAction,GameState
 from backend.services.environments.research_rollouts import policy,json_action
 arcade=arc_agi.Arcade(environments_dir=str(Path(c['workspace_root'])/'.lab/arc-games'),recordings_dir=str(out/'recordings'))
 try:
  rows=[]
  for game in c['game_ids']:
   if stopped:raise InterruptedError('Stopped by user')
   env=arcade.make(game,seed=c['seed'],save_recording=True)
   if env is None:raise ValueError('Public ARC game could not be loaded: '+game)
   obs=env.reset();messages=[{'role':'system','content':'Play this unfamiliar interactive environment. Observe the visible integer grid, available actions and state; learn through actions. Return only JSON: {"action":"ACTION1"} or a complex action with "x" and "y" coordinates. Do not assume hidden goals.'}]
   game_started=time.monotonic()
   for index in range(c['max_steps']):
    if time.monotonic()-game_started>c['task_timeout_seconds']:raise TimeoutError('ARC game exceeded its configured time budget')
    if stopped:raise InterruptedError('Stopped by user')
    visible=clean(obs)
    frames=getattr(obs,'frame',[])
    if not frames:raise ValueError('ARC observation has no visible frame')
    visible['grid']=frames[-1].tolist() if hasattr(frames[-1],'tolist') else frames[-1]
    messages.append({'role':'user','content':json.dumps({'observation':visible,'available_actions':[a.name for a in env.action_space]},default=str)})
    response=policy({**c,'policy_model':c['policy_model']},[messages[0],*messages[1:][-16:]],seed=c['seed']);action=json_action(response)
    name=action.get('action');available={a.name:a for a in env.action_space}
    if name not in available:raise ValueError('ARC agent chose an unavailable action')
    chosen=available[name];data={k:action[k] for k in ('x','y') if k in action}
    if chosen.is_complex() and (set(data)!={'x','y'} or any(type(v) is not int or not 0<=v<64 for v in data.values())):raise ValueError('Complex ARC actions require integer x/y in 0..63')
    event(writer,c,'agent_step',doc_id=game,prompt=messages[-1]['content'],output=response,sample={'step':index,'visible_frame':visible})
    messages.append({'role':'assistant','content':response});obs=env.step(chosen,data=data)
    if obs and obs.state in (GameState.WIN,GameState.GAME_OVER):break
   rows.append({'game':getattr(obs,'game_id',game),'requested_game':game,'actions':index+1,'state':str(obs.state) if obs else None})
  card=clean(arcade.get_scorecard())
  if not card:raise ValueError('ARC SDK returned no scorecard')
  atomic_json(out/'scorecard.json',card);event(writer,c,'scorecard',sample=card)
  return {'protocol':'ARC-AGI Toolkit 0.9.10 · Studio grid JSON agent','trials':rows,'scorecard':card,'metrics':{'games':len(rows),'actions':sum(r['actions'] for r in rows),'sdk_score':card.get('score'),'levels_completed':card.get('total_levels_completed'),'levels_total':card.get('total_levels')},'partial':True,'score_note':'Selected public games and a Studio scaffold; SDK score is on its native scale, not a claim of an official ARC Prize leaderboard result.'}
 finally:
  arcade.close_scorecard()


def main():
 global stopped
 p=argparse.ArgumentParser();p.add_argument('--config',required=True);a=p.parse_args();c=json.loads(Path(a.config).read_text());out=Path(c['output_dir']);started=time.monotonic()
 def stop(*a):
  global stopped
  stopped=True
 signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
 sys.stdout=RedactedStream(sys.stdout);sys.stderr=RedactedStream(sys.stderr)
 os.environ['MSWEA_COST_TRACKING']='ignore_errors'
 os.environ['MSWEA_GLOBAL_CONFIG_DIR']=str(out/'mini-config')
 os.environ['MAH_ENV_POLICY_TOKEN']=os.getenv('MAH_AGENT_POLICY_TOKEN','')
 with_writer=Writer(out,budget_mb=c['max_trace_mb'])
 try:
  event(with_writer,c,'trial',sample={'phase':'start','spec':SPECS[c['benchmark']]})
  result=asyncio.run(harbor_run(c,out,with_writer)) if SPECS[c['benchmark']]['runtime']=='harbor' else tau_run(c,out,with_writer) if c['benchmark']=='tau_bench_20' else arc_run(c,out,with_writer)
  result=clean({**result,'benchmark':c['benchmark'],'status':'stopped' if stopped else 'completed','elapsed_seconds':time.monotonic()-started,'configuration':{k:v for k,v in c.items() if k not in ('stage','task','output_dir','metrics_path')},'spec':SPECS[c['benchmark']]})
  atomic_json(out/'result.json',result)
  with (out/'records.jsonl').open('w') as handle:
   for row in result.get('trials',[]):handle.write(json.dumps(row)+'\n')
 except BaseException as e:
  event(with_writer,c,'error',error=str(e),outcome='error');raise
 finally:with_writer.close()

if __name__=='__main__':main()
