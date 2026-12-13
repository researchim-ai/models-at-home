"""Small live smoke of curated public sources. Downloads streaming samples, never executes dataset code.
Usage: python scripts/validate-agent-data.py --output /tmp/agent-data-validation.json
"""
import argparse
import json
from pathlib import Path
import sys
import tempfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.routes.environments import DataRequest
from backend.services.environments.agent_data import prepare
from backend.services.environments.data_catalog import DATASETS
p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--case',default='');args=p.parse_args()
results=[]
for source in DATASETS:
    if args.case and args.case!=source['id']:continue
    with tempfile.TemporaryDirectory(prefix='mah-agent-live-') as folder:
        try:
            c=DataRequest(dataset_id=source['id'],limit=2,validation_fraction=0).model_dump()
            result=prepare(c,Path(folder)/'data',Path(folder)/'metrics.json')
            if result['invalid']:raise ValueError('Sample includes invalid records: '+str(result['diagnostics']))
            report={'id':source['id'],'repo':source['repo'],'split':source['split'],'passed':True,**{key:result[key] for key in ('target','counts','scanned','invalid','filtered','revision')}}
        except Exception as error:report={'id':source['id'],'passed':False,'error':str(error)[:1000]}
        results.append(report);print(json.dumps(report),flush=True)
if not results:raise ValueError('No matching source')
Path(args.output).write_text(json.dumps(results,indent=2))
if not all(row['passed'] for row in results):sys.exit(1)
