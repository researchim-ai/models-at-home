import argparse
import json
from pathlib import Path
import signal
import sys
import traceback
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from backend.paths import atomic_json
from backend.services.environments.agent_data import prepare
p=argparse.ArgumentParser();p.add_argument('--config',required=True);args=p.parse_args();c=json.loads(Path(args.config).read_text());stopped=False

def stop(*_):
    global stopped
    stopped=True
signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
try:
    if c['mode']=='merge':
        from backend.services.environments.library import merge
        result=merge(c,c['output_dir'],c['metrics_path'],lambda:stopped)
    else:result=prepare(c,c['output_dir'],c['metrics_path'],lambda:stopped)
    if not (stopped and c['mode']=='merge'):atomic_json(Path(c['output_dir'])/'result.json',result)
    atomic_json(Path(c['metrics_path']),{'status':'stopped' if stopped else 'completed','stage':'environment_data',**result})
except Exception as error:
    if stopped:
        atomic_json(Path(c['metrics_path']),{'status':'stopped','stage':'environment_data'})
        sys.exit(0)
    atomic_json(Path(c['metrics_path']),{'status':'error','stage':'environment_data','error':str(error)})
    traceback.print_exc();sys.exit(1)
