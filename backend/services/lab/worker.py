"""Owned, stoppable workers for laboratory analysis and export jobs."""
import argparse
import json
import os
from pathlib import Path
import signal
import sys
import time
import traceback
import threading
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from backend.paths import atomic_json


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);args=parser.parse_args()
    c=json.loads(Path(args.config).read_text());output=Path(c['output_dir']);output.mkdir(parents=True,exist_ok=True);metrics=Path(c['metrics_path'])
    stopped=[False]
    def stop(*args):stopped[0]=True
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    started=time.monotonic()
    def progress(value):atomic_json(metrics,{'stage':c['stage'],'elapsed_seconds':time.monotonic()-started,**value})
    def expired():
        progress({'status':'error','error':'Laboratory job exceeded its wall-time limit'})
        os._exit(1)
    timer=threading.Timer(c.get('timeout_seconds',7200 if c['task']=='model_export' else 1800),expired);timer.daemon=True;timer.start()
    try:
        progress({'status':'initializing'})
        task=c['task']
        if task in ('agent_benchmark','agent_benchmark_setup'):
            from backend.services.agent_benchmarking.runtime import run,install
            result=(install if task=='agent_benchmark_setup' else run)(c,output,progress,lambda:stopped[0])
        elif task=='benchmarking':
            from backend.services.benchmarking.runner import run
            result=run(c,output,progress,lambda:stopped[0])
        elif task=='benchmark_sandbox':
            from backend.services.benchmarking.code_sandbox import build
            result=build(output,progress,lambda:stopped[0])
        elif task=='benchmark_setup':
            from backend.services.benchmarking.runner import install
            result=install(output,progress,lambda:stopped[0])
        elif task=='evaluation':
            from backend.services.lab.evaluation import evaluate
            result=evaluate(c,output,progress,lambda:stopped[0])
        elif task=='interpretability':
            from backend.services.lab.interpretability import analyze
            result=analyze(c,output,progress,lambda:stopped[0])
        elif task=='data_audit':
            from backend.services.lab.data_quality import audit
            result=audit(c,output,progress,lambda:stopped[0])
        elif task=='data_version':
            from backend.services.lab.data_quality import version
            result=version(c,output,progress,lambda:stopped[0])
        elif task=='model_export':
            from backend.services.lab.registry import export
            result=export(c,output,progress,lambda:stopped[0])
        elif task=='data_mix':
            from backend.services.environments.library import merge
            result=merge(c,output,metrics,lambda:stopped[0])
        else:raise ValueError('Unknown laboratory task')
        if stopped[0]:progress({'status':'stopped'});return
        atomic_json(output/'result.json',result)
        atomic_json(metrics,{'stage':c['stage'],'status':'completed','elapsed_seconds':time.monotonic()-started,'summary':result.get('metrics',result.get('counts',{}))})
    except Exception as error:
        progress({'status':'stopped' if stopped[0] else 'error','error':str(error)})
        traceback.print_exc()
        if not stopped[0]:sys.exit(1)
    finally:timer.cancel()


if __name__=='__main__':main()
