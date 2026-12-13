"""Run with a Python containing optional providers. No model weights or paid API required.
python scripts/validate-environment-providers.py --output /tmp/provider-validation.json
Real upstream generators/scorers + real TextArena games. Model HTTP uses a scripted test server.
"""
import argparse
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from importlib.metadata import version
import json
from pathlib import Path
import random
import re
import sys
import tempfile
import threading
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.routes.environments import DataRequest
from backend.services.environments.agent_data import prepare
from backend.services.environments.providers import REASONING_TASKS,CORE_TASKS
p=argparse.ArgumentParser();p.add_argument('--output',required=True);args=p.parse_args()
results=[]

def run(c,name):
    with tempfile.TemporaryDirectory(prefix='mah-env-live-') as folder:
        result=prepare(c,Path(folder)/'data',Path(folder)/'metrics.json')
        rows=[json.loads(line) for line in Path(result['train_path']).read_text().splitlines()]
        if c['generator'] in ('reasoning-core','reasoning-gym'):
            assert all(row['verification']['reference_score']>=.999 for row in rows)
        raw=[]
        if result.get('rollouts_path'):
            raw=[json.loads(line) for line in Path(result['rollouts_path']).read_text().splitlines()]
        return result,rows,raw

for provider,tasks,key in [('reasoning-gym',REASONING_TASKS,'reasoning_task'),('reasoning-core',CORE_TASKS,'core_task')]:
    for task in tasks:
        try:
            c=DataRequest(mode='generate',generator=provider,limit=3,validation_fraction=0,**{key:task}).model_dump()
            result,rows,_=run(c,task);_,repeat,_=run(c,task)
            assert rows==repeat,'Provider output is not repeatable with the same seed'
            item={'provider':provider,'task':task,'passed':True,'version':version(provider),'exported':result['counts']['train'],'reference_verified':True,'repeatable':True}
        except Exception as error:item={'provider':provider,'task':task,'passed':False,'error':f'{type(error).__name__}: {error}'[:1000]}
        results.append(item);print(json.dumps(item),flush=True)

class Policy(BaseHTTPRequestHandler):
    def log_message(self,*_):pass
    def do_POST(self):
        request=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        observation=request['messages'][-1]['content']
        if 'Tic Tac Toe' in observation:
            moves=re.findall(r'\[(\d)\]',observation.rsplit('Available Moves:',1)[-1]);action='['+moves[0]+']'
        elif 'Nim' in observation:
            # Public observation prints the current pile sizes. This test policy
            # returns an intentionally invalid action to verify environment rewards,
            # rather than reading private state or fabricating successful play.
            action='[99 1]'
        else:action='[0]'
        data=json.dumps({'choices':[{'message':{'content':action},'finish_reason':'stop'}]}).encode()
        self.send_response(200);self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
server=ThreadingHTTPServer(('127.0.0.1',0),Policy);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
try:
    for game,mode,winners in [('TicTacToe-v0','baseline',True),('TicTacToe-v0','model',True),('Nim-v0','model',False),('ConnectFour-v0','model',False)]:
        try:
            c=DataRequest(mode='generate',generator='textarena',textarena_game=game,policy_mode=mode,policy_url=f'http://127.0.0.1:{server.server_port}/v1',policy_model='scripted-test-policy',limit=4,rollout_steps=48,keep_winners_only=winners,validation_fraction=0).model_dump()
            result,rows,raw=run(c,game)
            assert len(raw)==4 and rows
            assert all('environment_metadata' in row for row in rows)
            if winners:assert all(row['environment_metadata']['terminated'] and row['environment_metadata']['reward']>=1 for row in rows)
            item={'provider':'textarena','game':game,'policy':mode,'passed':True,'version':version('textarena'),'episodes':len(raw),'exported':len(rows),'model_endpoint':'scripted HTTP test policy' if mode=='model' else None,'winners_only':winners}
        except Exception as error:item={'provider':'textarena','game':game,'policy':mode,'passed':False,'error':f'{type(error).__name__}: {error}'[:1000]}
        results.append(item);print(json.dumps(item),flush=True)
finally:server.shutdown();server.server_close();thread.join(timeout=2)
Path(args.output).write_text(json.dumps({'python':sys.executable,'results':results},indent=2))
if not all(row['passed'] for row in results):sys.exit(1)
