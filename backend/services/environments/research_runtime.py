"""Research-profile validation and dependency checks. Probes do not launch tasks or VMs."""
import importlib.util
import importlib
import json
import os
from pathlib import Path
import shutil
import sys
from urllib.parse import urlsplit
from .research_profiles import profile

OPTION_KEYS = {
    'appworld': {'split','appworld_root'},
    'agent-world': {'workers','chains','attempts'},
    'envscaler': {'mode','env_items_path','task_items_path'},
    'webarena-infinity': {'web_app','difficulty','task_id'},
    'osworld': {'provider_name','path_to_vm','task_file','os_type','snapshot_name'},
    'androidworld': {'task','adb_path','console_port'},
    'theagentcompany': set(), 'bird-interact': set(),
}


def options(identifier, value):
    spec = profile(identifier)
    from .extra_profiles import IDS as EXTRA_IDS, options as extra_options
    if identifier in EXTRA_IDS:return extra_options(identifier,value)
    from .training_runtime import training_options
    if identifier in ('gem','smoldata','termgrade','programgym','automation-envs','harbor-local'):
        return training_options(identifier,value)
    try:
        data = json.loads(value)
    except ValueError as error:
        raise ValueError('Research options must be a JSON object') from error
    if not isinstance(data, dict) or set(data) - OPTION_KEYS[identifier]:
        raise ValueError('Unknown options for '+identifier+'; supported: '+', '.join(sorted(OPTION_KEYS[identifier])))
    data = {**spec['options'], **data}
    for key, value in data.items():
        if key in ('workers','chains','attempts','console_port'):
            limits = {'workers':(1,4), 'chains':(1,16), 'attempts':(1,100), 'console_port':(1024,65535)}
            lo, hi = limits[key]
            if type(value) is not int or not lo <= value <= hi:
                raise ValueError(f'{key} must be an integer in {lo}..{hi}')
        elif not isinstance(value, str) or len(value)>2000 or '\x00' in value:
            raise ValueError(key+' must be a string of at most 2000 characters')
    if data.get('split') not in (None,'train','dev') or data.get('mode') not in (None,'train','eval'):
        raise ValueError('Use AppWorld train/dev or EnvScaler train/eval; evaluation source remains in provenance')
    if data.get('provider_name') not in (None,'docker','vmware','virtualbox'):
        raise ValueError('Choose a locally configured docker, vmware or virtualbox provider')
    if data.get('difficulty') not in (None,'easy','medium','hard'):
        raise ValueError('Browser difficulty must be easy, medium or hard')
    if data.get('agent') not in (None,'gpt','claude','gemini-flash','gemini-pro','gemini-cu','claude-cu','kimi','qwen'):
        raise ValueError('Choose an upstream browser agent preset, not a local policy model ID')
    if data.get('web_app'):
        path = Path(data['web_app'])
        if path.is_absolute() or '..' in path.parts or '\\' in data['web_app']:
            raise ValueError('web_app must be relative to the upstream repository')
    return data


def policy_url(value):
    parsed = urlsplit(value)
    if parsed.scheme not in ('http','https') or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError('Use an http(s) policy URL without credentials/query/fragment')
    return value


def add_repo(identifier, root):
    if root:
        folder = Path(root).expanduser().resolve()
        sys.path.insert(0, str(folder))
        if identifier=='webarena-infinity':sys.path.insert(0,str(folder/'evaluation'))
        if identifier == 'envscaler':
            sys.path.insert(0, str(folder/'interact_with_env'))
        return folder
    return None


def probe(c):
    spec = profile(c['environment_profile'])
    if spec['id'] in ('agentevolver','agentdojo','workarena'):
        from .extra_probe import probe as extra_probe
        return extra_probe(c)
    if spec['id'] in ('gem','smoldata','termgrade','programgym','automation-envs','harbor-local'):
        from .training_runtime import probe as training_probe
        return training_probe(c)
    opts = options(spec['id'], c.get('research_options','{}'))
    root = add_repo(spec['id'], c.get('collector_cwd',''))
    checks=[]
    def check(name, ok, detail):
        checks.append({'name':name, 'ready':bool(ok), 'detail':detail})
    for marker in spec['markers']:
        check(marker, root is not None and (root/marker).exists(), 'Select the prepared upstream repository')
    if spec['module']:
        try:
            found = importlib.util.find_spec(spec['module']) is not None
        except (ImportError, ValueError, AttributeError):
            found = False
        detail=sys.executable
        if found:
            try:
                importlib.import_module({'appworld':'appworld','envscaler':'envscaler_env','osworld':'desktop_env.desktop_env','androidworld':'android_world.env.env_launcher','webarena-infinity':'vision_agents'}[spec['id']])
            except Exception as error:
                found=False;detail=type(error).__name__+': '+str(error)[:500]
        check('Import: '+spec['module'],found,detail)
    check('Pillow image/export support', importlib.util.find_spec('PIL') is not None, 'Install Pillow in this runtime')
    if spec['id']=='appworld':
        assets=opts.get('appworld_root') or os.environ.get('APPWORLD_ROOT','')
        check('Explicit AppWorld data root',bool(assets) and Path(assets).expanduser().is_dir(),'Set appworld_root or APPWORLD_ROOT to prepared assets; no implicit repository downloads')
        if found and assets:
            try:
                from appworld import load_task_ids,update_root
                update_root(str(Path(assets).expanduser().resolve()))
                ids=load_task_ids(opts['split'])
                check('AppWorld task assets',bool(ids),'Selected split: '+opts['split'])
            except Exception as error:
                check('AppWorld task assets',False,str(error)[:500])
    if spec['id']=='envscaler':
        for key in ('env_items_path','task_items_path'):
            value=opts.get(key,'')
            check(key,bool(value) and Path(value).expanduser().is_file(),'Select the actual released JSON assets; upstream defaults are placeholder filenames')
    if spec['id']=='webarena-infinity':
        check('Playwright Python runtime',importlib.util.find_spec('playwright') is not None,'Install Playwright and Chromium in this runtime')
        check('Browser application tasks',root is not None and (root/opts['web_app']/'real-tasks.json').is_file(),'Install the selected application and browser runtime upstream')
    if spec['id']=='agent-world':
        check('Graph synthesis entrypoint', root is not None and any((root/f).is_file() for f in ('graph_synth.py','graph_syth.py')), 'Actual releases may use graph_syth.py')
    if spec['id']=='osworld':
        path = Path(opts['task_file']).expanduser()
        check('Explicit task JSON', bool(opts['task_file']) and path.is_file(), 'Choose custom training tasks; benchmark membership is preserved')
        if opts['provider_name']=='docker':
            check('Docker executable', shutil.which('docker') is not None, 'VM provider/snapshot still needs a live launch check')
        check('Explicit VM path',bool(opts['path_to_vm']) and Path(opts['path_to_vm']).expanduser().exists(), 'Use the configured VM image/snapshot path')
    if spec['id']=='androidworld':
        adb = opts.get('adb_path') or shutil.which('adb')
        check('Android SDK adb', bool(adb) and Path(adb).is_file(), 'Configure adb_path and a running initialized emulator')
    if spec['runner']=='collector':
        from .external_collector import argv_config
        try:
            argv=argv_config(c.get('collector_argv','[]'))
            executable=Path(argv[0]).expanduser()
            found=executable.is_file() if executable.is_absolute() else shutil.which(argv[0]) is not None
            check('Installed collector command',found, 'Collector must write the documented messages JSONL export contract')
        except ValueError as error:
            check('Installed collector command', False, str(error))
    disk = shutil.disk_usage(root if root and root.is_dir() else Path.cwd()).free / 2**30
    try:
        import psutil
        ram = psutil.virtual_memory().available / 2**30
    except ImportError:
        ram = None
    return {'profile':spec['id'], 'dependencies_ready':all(x['ready'] for x in checks),
            'checks':checks, 'python':sys.executable, 'free_disk_gib':round(disk,2),
            'free_ram_gib':round(ram,2) if ram is not None else None,
            'resources':spec['resources'], 'setup_note':spec['setup_note'],
            'live_verified':False,
            'note':'Dependency check only. Task assets, services, evaluator and policy are verified during an actual collection. This does not estimate policy VRAM or training time.'}
