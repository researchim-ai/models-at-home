import json,os,shutil,subprocess,sys,time
from pathlib import Path
from backend.paths import atomic_json
from backend.services.environments.research_runtime import policy_url

SWE_SHA='66f92766bba642462d4bbe5479e83f91f9211862'
TAU_SHA='989d3285ae669e49503324bdb9981bf14fccedeb'
SPECS={
 'terminal_bench_41':{'name':'Terminal-Bench 4.1','runtime':'harbor','version':'4.1.0','source':'https://www.tbench.ai/run','note':'Official Harbor terminus-2 scaffold; Docker only. Some 4.1 tasks need GPU containers. Subsets and step/time budgets are explicit.'},
 'swe_pro_v2':{'name':'SWE-bench Pro V2 · Public / HARD-51','runtime':'harbor','version':SWE_SHA,'source':'https://github.com/scaleapi/SWE-bench_Pro-os/tree/'+SWE_SHA+'/v2','note':'Official HostMiniSweAgent, offline agent phase, then PatchReplayAgent in fresh sandboxes. Authoritative score is the regrade result; no v1 substitution.'},
 'arc_agi_3':{'name':'ARC-AGI-3 · public games','runtime':'arc','version':'arc-agi==0.9.10','source':'https://docs.arcprize.org/','note':'Official SDK and scorecard. Studio JSON action agent with an explicit 8-observation context window, not a leaderboard scaffold. Game IDs and seeds are recorded; API/available public game access required.'},
 'tau_bench_20':{'name':'τ-bench 2.0 · text','runtime':'tau','version':TAU_SHA,'source':'https://github.com/sierra-research/tau2-bench/tree/'+TAU_SHA,'note':'Official frozen text benchmark manifest, separate user simulator, languages en/es/pt/hi/zh/ko. Voice needs a different audio-capable policy and is not disguised as a text run.'},
}

def folder(root,kind):return Path(root)/'.lab/agent-benchmark-runtimes'/kind

def python(root,kind):return Path(sys.executable)

def source(root,kind):return Path(root)/'.lab/agent-benchmark-sources'/kind

def status(root,identifier):
 spec=SPECS[identifier];home=folder(root,spec['runtime']);ready=home/'ready.json'
 data=json.loads(ready.read_text()) if ready.is_file() else {}
 expected={'harbor':'0.27.0','arc':'0.9.10','tau':TAU_SHA}[spec['runtime']]
 import importlib.util
 present=importlib.util.find_spec({'harbor':'harbor','arc':'arc_agi','tau':'tau2'}[spec['runtime']]) is not None
 return {**spec,'id':identifier,'ready':data.get('version')==expected and present and python(root,spec['runtime']).is_file(),'python':str(python(root,spec['runtime']))}

def preflight(root,c):
 spec=status(root,c['benchmark']);checks=[{'name':'Shared Studio runtime','ready':spec['ready'],'detail':spec['python']}]
 policy_url(c['policy_url'])
 from urllib.request import Request,build_opener
 from backend.services.environments.transport import NoRedirect
 try:
  with build_opener(NoRedirect).open(Request(c['policy_url'].rstrip('/')+'/models',headers={'Authorization':'Bearer '+os.environ['MAH_AGENT_POLICY_TOKEN']} if os.environ.get('MAH_AGENT_POLICY_TOKEN') else {}),timeout=8) as r:body=r.read(100_001)
  if len(body)>100000:raise ValueError('Model list exceeds 100 KB')
  models=json.loads(body).get('data',[])
  if c['policy_model'] not in [m.get('id') for m in models if isinstance(m,dict)]:raise ValueError('Selected agent model is absent from endpoint /models')
  checks.append({'name':'Model endpoint','ready':True,'detail':c['policy_url']})
 except Exception as e:checks.append({'name':'Model endpoint','ready':False,'detail':str(e)[:500]+' (set MAH_AGENT_POLICY_TOKEN for authenticated endpoints)'})
 if spec['runtime']=='harbor':
  try:
   r=subprocess.run(['docker','info','--format','{{.ServerVersion}}'],capture_output=True,text=True,timeout=8)
   checks.append({'name':'Docker daemon','ready':r.returncode==0,'detail':r.stdout.strip() or r.stderr[-500:]})
  except (OSError,subprocess.TimeoutExpired) as e:checks.append({'name':'Docker daemon','ready':False,'detail':str(e)})
 if c['benchmark']=='terminal_bench_41' and not c.get('task_ids'):
  try:
   r=subprocess.run(['docker','info','--format','{{json .Runtimes}}'],capture_output=True,text=True,timeout=8)
   gpu='nvidia' in r.stdout
  except (OSError,subprocess.TimeoutExpired):gpu=False
  checks.append({'name':'GPU containers for unfiltered Terminal-Bench 4.1','ready':gpu,'detail':'The unfiltered suite contains GPU tasks. Configure NVIDIA Container Toolkit or explicitly select known CPU task IDs.'})
 if spec['runtime']=='harbor':
  import psutil
  ram=psutil.virtual_memory().available/2**30
  checks.append({'name':'Container RAM + host headroom','ready':ram>=c['memory_gib']+1,'detail':f"{ram:.1f} GiB available; configured container {c['memory_gib']} GiB + 1 GiB host headroom"})
 free=shutil.disk_usage(root).free/2**30
 checks.append({'name':'Free disk','ready':free>(10 if spec['runtime']=='harbor' else 1),'detail':f'{free:.1f} GiB free; container images may need substantially more disk'})
 if c['benchmark']=='tau_bench_20':
  policy_url(c['user_url'])
  try:
   token=os.getenv('MAH_AGENT_USER_TOKEN') or os.getenv('MAH_AGENT_POLICY_TOKEN')
   with build_opener(NoRedirect).open(Request(c['user_url'].rstrip('/')+'/models',headers={'Authorization':'Bearer '+token} if token else {}),timeout=8) as r:body=r.read(100001)
   if len(body)>100000:raise ValueError('User model list exceeds 100 KB')
   if c['user_model'] not in [m.get('id') for m in json.loads(body).get('data',[]) if isinstance(m,dict)]:raise ValueError('Selected simulated-user model is absent from endpoint /models')
   checks.append({'name':'Simulated-user endpoint','ready':True,'detail':c['user_url']})
  except Exception as e:checks.append({'name':'Simulated-user endpoint','ready':False,'detail':str(e)[:500]})
  checks.append({'name':'Separate simulated user','ready':bool(c['user_model'].strip()),'detail':c['user_model']+' @ '+c['user_url']})
 return {'ready':all(x['ready'] for x in checks),'checks':checks,'spec':spec,'note':spec['note'],'scope':'subset' if c['limit'] else 'full','estimated_seconds':None,'estimate_note':'Duration depends on agent tokens, container builds and verifiers; no invented ETA. Per-task and wall-time limits are enforced.'}

def command(args,log,cancelled,timeout=3600,env=None):
 started=time.monotonic()
 with Path(log).open('a',encoding='utf-8') as out:
  p=subprocess.Popen([str(v) for v in args],stdout=out,stderr=out,env=env)
  try:
   while p.poll() is None:
    if cancelled():raise InterruptedError('Stopped by user')
    if time.monotonic()-started>timeout:raise TimeoutError('Agent benchmark command exceeded its wall-time limit')
    time.sleep(.2)
   if p.returncode:raise ValueError(f'Official harness exited with code {p.returncode}; inspect worker log')
  finally:
   if p.poll() is None:
    p.terminate()
    try:p.wait(timeout=20)
    except subprocess.TimeoutExpired:p.kill();p.wait()

def checkout(root,kind,repo,sha,log,cancelled):
 target=source(root,kind)
 if (target/'.git').is_dir():
  actual=subprocess.check_output(['git','-C',str(target),'rev-parse','HEAD'],text=True).strip()
  if actual==sha:return target
  raise ValueError('Unexpected source revision; remove the failed isolated runtime source before retrying')
 target.mkdir(parents=True,exist_ok=True)
 env={**os.environ,'GIT_LFS_SKIP_SMUDGE':'1','GIT_TERMINAL_PROMPT':'0'}
 for args in (['git','init',str(target)],['git','-C',str(target),'fetch','--depth','1','https://github.com/'+repo,sha],['git','-C',str(target),'checkout','--detach','FETCH_HEAD']):command(args,log,cancelled,600,env)
 return target

def compatible_tau_source(upstream):
 # Preserve the pinned checkout. Only metadata is patched in an owned build copy.
 target=upstream.with_name(upstream.name+'-studio')
 metadata=(upstream/'pyproject.toml').read_text()
 old='"litellm>=1.80.15,<1.82.7"'
 if metadata.count(old)!=1 or metadata.count('version = "2.0.0"')!=1:
  raise ValueError('Unexpected tau2 metadata; compatibility patch must be reviewed')
 if target.exists():shutil.rmtree(target)
 shutil.copytree(upstream,target,ignore=shutil.ignore_patterns('.git','__pycache__','.venv'))
 (target/'pyproject.toml').write_text(metadata.replace(old,'"litellm>=1.92.0,<2"').replace('version = "2.0.0"','version = "2.0.0+mah.1"'))
 atomic_json(target/'STUDIO_PATCH.json',{'upstream_revision':TAU_SHA,'changes':['litellm dependency range compatible with Harbor'],'python_sources_changed':False})
 return target

def install(c,output,progress,cancelled):
 root=Path(c['workspace_root']);kind=SPECS[c['benchmark']]['runtime'];home=folder(root,kind);home.mkdir(parents=True,exist_ok=True);(home/'ready.json').unlink(missing_ok=True)
 progress({'status':'running','phase':'checking_shared_environment'})
 log=Path(output).parent/'stdout.log';bootstrap=sys.executable
 version=json.loads(subprocess.check_output([bootstrap,'-c','import sys,json;print(json.dumps(list(sys.version_info[:2])))'],text=True,timeout=10))
 if tuple(version)<(3,12) or (kind=='tau' and tuple(version)>=(3,14)):raise ValueError('Agent SDK requires Python 3.12/3.13; set MAH_AGENT_PYTHON to a compatible Python executable')
 py=python(root,kind)
 progress({'status':'running','phase':'installing_official_harness'})
 if kind=='harbor':
  packages=['harbor==0.27.0','mini-swe-agent==2.4.6']
  checkout(root,'swe','scaleapi/SWE-bench_Pro-os',SWE_SHA,log,cancelled)
 elif kind=='tau':packages=[str(compatible_tau_source(checkout(root,'tau','sierra-research/tau2-bench',TAU_SHA,log,cancelled)))]
 else:packages=['arc-agi==0.9.10']
 from backend.services.runtime_environment import pip_install_command, package_install_lock
 with package_install_lock():
  command(pip_install_command(packages),log,cancelled,1800)
  command([sys.executable,'-m','pip','check'],log,cancelled,120)
 check={'harbor':'from harbor.job import Job; import minisweagent','arc':'import arc_agi; from arcengine import GameAction','tau':'from tau2.data_model.simulation import Results; from tau2.cli import main'}[kind]
 command([py,'-c',check],log,cancelled,120)
 atomic_json(home/'ready.json',{'version':{'harbor':'0.27.0','arc':'0.9.10','tau':TAU_SHA}[kind]})
 return {'runtime':kind,'status':'ready','python':str(py)}

def run(c,output,progress,cancelled):
 py=python(c['workspace_root'],SPECS[c['benchmark']]['runtime'])
 if not status(c['workspace_root'],c['benchmark'])['ready']:raise ValueError('Install the selected agent benchmark runtime first')
 progress({'status':'running','phase':'official_agent_harness'})
 command([py,'-m','backend.services.agent_benchmarking.worker','--config',str(Path(output).parent/'config.json')],Path(output).parent/'stdout.log',cancelled,c['timeout_seconds']-60)
 path=Path(output)/'result.json'
 if not path.is_file():raise ValueError('Harness completed without a normalized result')
 return json.loads(path.read_text())
