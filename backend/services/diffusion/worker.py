"""One bounded local job per process; no model GPU state in the API."""
import argparse
import contextlib
import json
from pathlib import Path
import sys
import traceback
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from backend.paths import atomic_json

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);parser.add_argument('--probe',action='store_true');args=parser.parse_args()
    c=json.loads(Path(args.config).read_text());metrics=Path(c['metrics_path'])
    try:
        with contextlib.redirect_stdout(sys.stderr):
            from backend.services.diffusion.runtime import probe,train,generate
            if args.probe:result=probe(c)
            elif c['operation']=='train':result=train(c,metrics)
            else:
                atomic_json(metrics,dict(status='generating',stage='diffusion'))
                result=generate(c,c['output_dir'])
        if args.probe:print(json.dumps(result,allow_nan=False))
        else:
            atomic_json(Path(c['output_dir'])/'result.json',result)
            previous=json.loads(metrics.read_text()) if metrics.exists() else {}
            atomic_json(metrics,{**previous,'status':'completed','stage':'diffusion',**{k:v for k,v in result.items() if k!='tokens'}})
    except Exception as error:
        if not args.probe:atomic_json(metrics,dict(status='error',stage='diffusion',error=str(error)))
        traceback.print_exc();sys.exit(1)
