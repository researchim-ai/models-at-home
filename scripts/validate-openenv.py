"""Real OpenEnv protocol smoke. Run with the shared Studio Python.
No paid API or model weights: the model-path check uses a scripted local completion server.
"""
import argparse
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
from pathlib import Path
import sys
import tempfile
import threading
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.services.environments.agent_data import prepare
p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--docker',action='store_true');args=p.parse_args()
class Policy(BaseHTTPRequestHandler):
    def do_POST(self):
        payload=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        content=payload['messages'][-1]['content']
        observation=json.loads(content.rsplit('Visible observation:\n',1)[-1])
        action=json.dumps({'tool_name':'echo_message','arguments':{'message':'Studio smoke'}} if 'Available tools (JSON):' in content else {'answer':observation['a']+observation['b']})
        data=json.dumps({'choices':[{'message':{'content':action},'finish_reason':'stop'}]}).encode()
        self.send_response(200);self.send_header('Content-Type','application/json');self.end_headers();self.wfile.write(data)
    def log_message(self,*args):pass
server=ThreadingHTTPServer(('127.0.0.1',0),Policy);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
reports=[]
try:
    for mode in ['baseline','model']+(['docker'] if args.docker else []):
        c={'mode':'generate','generator':'openenv','openenv_demo':True,'environment_profile':'demo','environment_instruction':'Solve the visible task.','environment_reset':'{}','policy_mode':'model' if mode=='docker' else mode,'policy_model':'scripted-smoke','policy_url':'http://127.0.0.1:'+str(server.server_port)+'/v1','policy_tokens':64,'limit':3,'rollout_steps':2,'seed':42,'keep_winners_only':True,'min_episode_reward':1,'max_export_mb':16,'target':'llm','validation_fraction':0}
        if mode=='docker':c.update(openenv_demo=False,openenv_docker=True,environment_repo='openenv/echo_env',limit=2,keep_winners_only=False)
        with tempfile.TemporaryDirectory(prefix='mah-openenv-check-') as folder:
            result=prepare(c,Path(folder)/'data',Path(folder)/'metrics.json')
            rows=list(map(json.loads,Path(result['train_path']).read_text().splitlines()))
            assert result['counts']['train']==(4 if mode=='docker' else 3) and result['invalid']==0
            if mode=='docker':
                raw=list(map(json.loads,Path(result['rollouts_path']).read_text().splitlines()))
                assert len(raw)==2 and all(not step['next_observation'].get('error') for episode in raw for step in episode['steps'])
                assert all('echo_message' in row['prompt'] and row['environment_metadata']['container_image_digest'] for row in rows)
            else:assert all(row['environment_metadata']['reward']==1 and row['environment_metadata']['terminated'] and row['environment_metadata']['schema_validated'] for row in rows)
            reports.append({'mode':mode,'passed':True,'real_server':True,'model_is_scripted':mode in ('model','docker'),'runtime':result['revision'],'counts':result['counts'],'invalid':result['invalid']})
finally:server.shutdown();server.server_close();thread.join(5)
Path(args.output).write_text(json.dumps(reports,indent=2));print(json.dumps(reports))
