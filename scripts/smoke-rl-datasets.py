"""Real HF -> Studio task pool -> fixture HTTP model -> scores -> library. No trained policy."""
import json,sys,os,tempfile,threading,time
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse
parser=argparse.ArgumentParser(description='Real HF/API smoke check with a deterministic fixture policy; no actual LLM/VLM or GPU training')
parser.add_argument('--report',required=True)
args=parser.parse_args()
work=Path(tempfile.mkdtemp(prefix='mah-live-rl-workflow-'));os.environ['MODELS_AT_HOME_ROOT']=str(work/'workspace');references={};requests=[]
class Handler(BaseHTTPRequestHandler):
 def log_message(self,*args):pass
 def do_POST(self):
  body=json.loads(self.rfile.read(int(self.headers['Content-Length'])));requests.append(body);key=body['model'];task=references[key]
  if task['task_metadata']['native_verifier']:
   reference=task['task_spec']['reference'];reference=reference[0] if isinstance(reference,list) else reference
   answer=json.dumps({'answer':reference})
  else:answer='Proposed code candidate; fixture only, not executed'
  data=json.dumps({'choices':[{'message':{'content':answer},'finish_reason':'stop'}]}).encode();self.send_response(200);self.send_header('Content-Type','application/json');self.end_headers();self.wfile.write(data)
server=ThreadingHTTPServer(('127.0.0.1',0),Handler);threading.Thread(target=server.serve_forever,daemon=True).start()
from fastapi.testclient import TestClient
from backend.api import app
from backend.services import processes
client=TestClient(app)
def wait(run):
 deadline=time.monotonic()+120
 while time.monotonic()<deadline:
  d=client.get('/api/environments/data/jobs/'+run).json()
  if not d['running'] and d['metrics']['status'] not in ('initializing','running'):break
  time.sleep(.1)
 if d['metrics']['status']!='completed':print(client.get('/api/environments/data/jobs/'+run+'/logs').text)
 assert d['metrics']['status']=='completed',d
 return d
results=[]
try:
 for identifier,target in [('rl-gsm8k','llm'),('rl-geometry3k','vlm'),('rl-apps','llm')]:
  response=client.post('/api/environments/data/jobs',json={'mode':'hub','dataset_id':identifier,'limit':1,'validation_fraction':0});response.raise_for_status();pool=wait(response.json()['run_id']);run=pool['run_id']
  task=client.get('/api/environments/data/jobs/'+run+'/records/0').json()['record'];references[identifier]=task
  caps=pool['result']['task_capabilities'];cfg={'mode':'generate','generator':'rl-tasks','task_source_run':run,'policy_model':identifier,'policy_url':'http://127.0.0.1:'+str(server.server_port)+'/v1','target':target,'limit':1,'validation_fraction':0,'rl_candidates_per_task':2,'rl_generation_mode':'verified' if caps['native_verified'] else 'candidates','keep_winners_only':caps['native_verified']}
  response=client.post('/api/environments/data/jobs',json=cfg);response.raise_for_status();generated=wait(response.json()['run_id'])
  raw=client.get('/api/environments/data/jobs/'+generated['run_id']+'/rollouts').json()['rows'];assert len(raw)==2
  if target=='vlm':assert any(isinstance(m['content'],list) for m in requests[-1]['messages'])
  results.append({'source':identifier,'status':'passed','source_revision':pool['result']['revision'],'pool_modality':caps['modalities'],'sft_targets':generated['result']['counts']['train'],'candidate_rewards':[r['record']['environment_metadata']['reward'] for r in raw],'raw_api':'passed'})
  print(json.dumps(results[-1]),flush=True)
 report={'checked_on':'2026-11-27','policy':'deterministic fixture HTTP policy, not an actual LLM/VLM','real_hf_import':True,'workflow':'API Hub import -> owned task pool -> model requests -> answer checks/unscored code candidate -> raw inspection and SFT library','results':results,'model_calls':len(requests),'code_executed':False,'gpu_training_tested':False}
 Path(args.report).write_text(json.dumps(report,indent=2))
finally:processes.shutdown();server.shutdown();server.server_close()
