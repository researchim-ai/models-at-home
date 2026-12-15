"""Isolated owned environment process; stop closes the active environment."""
import argparse
import contextlib
import json
from pathlib import Path
import signal
import sys
import traceback
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from backend.paths import atomic_json
from backend.services.environments.collector import collect,probe
p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--probe',action='store_true');args=p.parse_args()
c=json.loads(Path(args.config).read_text());stopped=False

def stop(*_):
    global stopped
    stopped=True
signal.signal(signal.SIGTERM,stop)
signal.signal(signal.SIGINT,stop)
try:
    if c['policy'] == 'ngu':
        import torch
        torch.set_num_threads(1)
    with contextlib.redirect_stdout(sys.stderr):result=probe(c) if args.probe else collect(c,c['output_dir'],c['metrics_path'],lambda:stopped)
    if args.probe:print(json.dumps(result,allow_nan=False))
    else:
        atomic_json(Path(c['output_dir'])/'result.json',result)
        atomic_json(Path(c['metrics_path']),{**result,'stage':'environments','status':'stopped' if stopped else 'completed'})
except Exception as error:
    if not args.probe:atomic_json(Path(c['metrics_path']),{'status':'error','stage':'environments','error':str(error)})
    traceback.print_exc();sys.exit(1)
