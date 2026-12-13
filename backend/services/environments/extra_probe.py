"""Dependency checks only; no browser launch or task mutation during preflight."""
import importlib
from importlib.metadata import version
import os
from pathlib import Path
import shutil
import sys
from .extra_profiles import options
from .research_profiles import profile


def probe(c):
 spec=profile(c['environment_profile']);opts=options(spec['id'],c.get('research_options','{}'));checks=[]
 def check(name,ok,detail):checks.append({'name':name,'ready':bool(ok),'detail':detail})
 try:
  if spec['id']=='agentevolver':
   from .extra_rollouts import service
   result=service(opts['service_url'],'get_env_profile',env_type=opts['env_type'],params={'split':'train'})
   ids=result.get('data',result.get('task_ids'))
   check('EnvService training tasks',isinstance(ids,list) and bool(ids),'Prepared service must return a nonempty train task list')
  elif spec['id']=='agentdojo':
   from agentdojo.task_suite import get_suite
   suite=get_suite(opts['benchmark_version'],opts['suite'])
   check('AgentDojo suite',bool(suite.user_tasks),'Installed agentdojo '+version('agentdojo'))
   check('Selected user task',not opts['task_id'] or opts['task_id'] in suite.user_tasks,opts['task_id'] or 'Tasks selected by offset')
   if opts['injection_task_id']:
    check('Selected injection task',opts['injection_task_id'] in suite.injection_tasks,opts['injection_task_id'])
    check('Injection fixture',Path(opts['injections_file']).expanduser().is_file(),'Existing JSON mapping of placeholder IDs to payloads')
  else:
   from browsergym.workarena import ATOMIC_TASKS
   from playwright.sync_api import sync_playwright
   check('WorkArena tasks',bool(ATOMIC_TASKS),'Installed browsergym-workarena '+version('browsergym-workarena'))
   check('Selected browser task',not opts['task_id'] or any(t.get_task_id()==opts['task_id'] for t in ATOMIC_TASKS),opts['task_id'] or 'Atomic tasks selected by offset')
   check('Explicit ServiceNow instance',all(os.environ.get(k) for k in ('SNOW_INSTANCE_URL','SNOW_INSTANCE_UNAME','SNOW_INSTANCE_PWD')),'Set SNOW_INSTANCE_URL, SNOW_INSTANCE_UNAME, SNOW_INSTANCE_PWD; credentials are not exported')
   with sync_playwright() as playwright:
    check('Chromium executable',Path(playwright.chromium.executable_path).is_file(),'Run playwright install chromium in this runtime')
  import PIL
  check('Pillow/export support',True,sys.executable)
 except Exception as error:check('Runtime/service check',False,type(error).__name__+': '+str(error)[:600])
 try:
  import psutil
  ram=round(psutil.virtual_memory().available/2**30,2)
 except ImportError:ram=None
 return {'profile':spec['id'],'dependencies_ready':all(r['ready'] for r in checks),'checks':checks,'python':sys.executable,
         'free_disk_gib':round(shutil.disk_usage(Path.cwd()).free/2**30,2),'free_ram_gib':ram,'resources':spec['resources'],
         'setup_note':spec['setup_note'],'live_verified':False,'note':'Dependency/service discovery only. A complete model rollout and evaluator result must still be checked.'}
