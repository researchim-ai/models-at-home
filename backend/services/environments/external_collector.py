"""Run a user-configured installed collector without a shell, then ingest its owned export."""
import json
import os
from pathlib import Path
import subprocess
import signal
import time
from backend.paths import safe_child,atomic_json
from .trace_import import file_rows


def argv_config(value):
    try:argv=json.loads(value)
    except ValueError as error:raise ValueError('Collector command must be a JSON array of arguments') from error
    if not isinstance(argv,list) or not 1<=len(argv)<=100 or any(not isinstance(arg,str) or not arg or '\x00' in arg for arg in argv):raise ValueError('Collector command needs 1..100 nonempty string arguments')
    if Path(argv[0]).name.lower() in ('sh','bash','zsh','cmd','cmd.exe','powershell','powershell.exe','pwsh','pwsh.exe'):raise ValueError('Choose the collector executable directly, not a shell')
    if Path(argv[0]).name.lower().startswith(('python','node')) and any(arg in ('-c','-e','--command','-encodedcommand') for arg in argv[1:]):raise ValueError('Inline interpreter commands are not supported; choose an installed entrypoint or script')
    if not any('{output_dir}' in arg for arg in argv):raise ValueError('Include {output_dir} so the collector writes a job-owned export')
    return argv


def rows(c,output,cancelled=lambda:False):
    from .agent_data import normalize
    output=Path(output);raw=output/'collector-output';raw.mkdir(exist_ok=True)
    replacements={'task_file':c.get('task_source_file',''),'output_dir':str(raw.resolve()),'episodes':str(c['limit']),'seed':str(c['seed']),'policy_url':c['policy_url'],'policy_model':c['policy_model']}
    argv=argv_config(c['collector_argv'])
    for key,value in replacements.items():argv=[arg.replace('{'+key+'}',value) for arg in argv]
    cwd=Path(c['collector_cwd']).expanduser() if c.get('collector_cwd') else Path.cwd()
    if not cwd.is_dir():raise ValueError('Collector working directory does not exist')
    path=safe_child(raw,c['collector_export'])
    atomic_json(output/'collector.json',{'argv':argv,'cwd':str(cwd),'export':str(path),'profile':c.get('environment_profile')})
    print('Starting installed collector without a shell: '+str(Path(argv[0]).name),flush=True)
    child=subprocess.Popen(argv,cwd=cwd,env=dict(os.environ,MAH_COLLECTOR_OUTPUT=str(raw.resolve())),start_new_session=os.name!='nt',creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name=='nt' else 0)
    try:
        deadline=time.monotonic()+c['collector_timeout']
        while child.poll() is None:
            if cancelled():return
            if time.monotonic()>deadline:raise ValueError('Collector exceeded the selected time limit')
            # Do not let an accidental verbose export fill the workspace.
            total=0
            for file in raw.rglob('*'):
                try:
                    if file.is_file() and not file.is_symlink():total+=file.stat().st_size
                except FileNotFoundError:continue
            if total>c['max_export_mb']*2**20:raise ValueError('Collector artifacts exceed the selected byte budget')
            time.sleep(.2)
        if cancelled():return
        if child.returncode:raise ValueError('Upstream collector exited with code '+str(child.returncode)+'; see the environment logs')
    finally:
        if os.name!='nt':
            try:os.killpg(child.pid,signal.SIGTERM)
            except ProcessLookupError:pass
        elif child.poll() is None:subprocess.run(['taskkill','/PID',str(child.pid),'/T','/F'],capture_output=True,timeout=10)
        try:child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            if os.name!='nt':
                try:os.killpg(child.pid,signal.SIGKILL)
                except ProcessLookupError:pass
            else:child.kill()
            child.wait(timeout=5)
    if cancelled():return
    total=sum(file.stat().st_size for file in raw.rglob('*') if file.is_file() and not file.is_symlink())
    if total>c['max_export_mb']*2**20:raise ValueError('Collector artifacts exceed the selected byte budget')
    if not path.exists():raise ValueError('Collector finished but the expected export was not found: '+c['collector_export'])
    if not path.resolve().is_relative_to(raw.resolve()):raise ValueError('Collector export escapes its job output folder')
    for row in file_rows(path,c['import_format'],c['max_export_mb']*2**20):
        if cancelled():break
        prepared=normalize(row,'custom',{**c,'mode':'import','local_path':str(path)})
        if c.get('generator')=='research' and c.get('keep_winners_only'):
            meta=prepared[0].get('environment_metadata',{}) if prepared else {}
            score=meta.get('reward')
            if meta.get('verification_scope')!='upstream_reference_chain_replay' and (score is None or meta.get('truncated') is True or score<c.get('min_episode_reward',1)):prepared=[]
        for item in prepared:
            if isinstance(row.get('trace_metadata'),dict):item.setdefault('trace_metadata',row['trace_metadata'])
        yield {**{key:row[key] for key in ('instance_id','episode_id','task_id','problem_id','session_id','source_group','id','environment_metadata','reference_score') if key in row},'_prepared_examples':prepared}
