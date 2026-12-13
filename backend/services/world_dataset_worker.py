"""Supervised dataset preparation process; no ML/GPU runtime required."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from backend.paths import atomic_json
from backend.services.world_dataset_import import prepare


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);parser.add_argument('--metrics',required=True)
    args=parser.parse_args();state={'status':'initializing','completed_episodes':0}
    def progress(**values):
        state.update(values);atomic_json(Path(args.metrics),state)
    try:
        c=json.loads(Path(args.config).read_text())
        result=prepare(c,progress)
        progress(status='completed',dataset=result,current_file='')
    except Exception as error:
        code=getattr(getattr(error,'response',None),'status_code',None)
        message=f'{type(error).__name__}: '
        if code in (401,403):message+='Hugging Face access required. Check the dataset license/access and HF_TOKEN.'
        elif code==404:message+='Pinned dataset file not found.'
        elif isinstance(error,(ValueError,ImportError,ModuleNotFoundError)):message+=str(error)
        else:message+='Check network, video decoder dependencies, disk space and retry.'
        progress(status='error',error=message)
        sys.exit(1)

if __name__=='__main__':main()
