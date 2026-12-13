"""Real upstream SDK + synthetic counter fixture + deterministic local policy (no model/GPU)."""
import json, os, sys, tempfile, threading, time
from pathlib import Path
import argparse
parser=argparse.ArgumentParser(description='Smoke-check a real upstream SDK using synthetic tasks and a deterministic local HTTP policy; no trained model is exercised')
parser.add_argument('--checkout',required=True,help='Prepared upstream checkout (SDK source/dependencies required)')
parser.add_argument('--report',required=True,help='Output JSON report path')
args=parser.parse_args()
args.checkout=str(Path(args.checkout).expanduser().resolve())
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
work=Path(tempfile.mkdtemp(prefix='mah-live-envscaler-'));os.environ['MODELS_AT_HOME_ROOT']=str(work/'workspace')
assets=work/'assets';assets.mkdir()
code='class CounterEnv:\n def __init__(self,config): self.value=config.get("value",0)\n def add(self,amount):\n  self.value+=amount\n  return {"value":self.value}\n'
envs={'counter':{'env_class_code':code,'environment_introduction':'A counter with add(amount).','constraints_rules':[],'tools':[{'name':'add','description':'Increase the counter','parameters':{'type':'object','properties':{'amount':{'type':'integer'}},'required':['amount']}}]}}
tasks=[{'task_id':'counter-'+str(i),'task':'Set the counter to '+str(i)+'.','env_id':'counter','env_class_name':'CounterEnv','init_config':{'value':0},'checklist_with_func':[{'check_func':'def check_func(final_state):\n return final_state["value"] == '+str(i)}]} for i in [3,7]]
(assets/'envs.json').write_text(json.dumps(envs));(assets/'tasks.json').write_text(json.dumps(tasks))
requests=[]
class Handler(BaseHTTPRequestHandler):
 def log_message(self,*args):pass
 def do_POST(self):
  body=json.loads(self.rfile.read(int(self.headers['Content-Length'])));requests.append(body)
  assert 'check_func' not in json.dumps(body), 'Reference evaluator leaked into policy context'
  history=body['messages'];turns=sum(m['role']=='assistant' for m in history)
  if turns: action={'name':'chat_with_user','arguments':{'content':'Task Completed'}}
  else: action={'name':'add','arguments':{'amount':int(history[1]['content'].split()[-1].rstrip('.'))}}
  data=json.dumps({'choices':[{'message':{'content':json.dumps(action)},'finish_reason':'stop'}]}).encode()
  self.send_response(200);self.send_header('Content-Type','application/json');self.end_headers();self.wfile.write(data)
server=ThreadingHTTPServer(('127.0.0.1',0),Handler);threading.Thread(target=server.serve_forever,daemon=True).start()
from fastapi.testclient import TestClient
from backend.api import app
from backend.services import processes
cfg={'mode':'generate','generator':'research','environment_profile':'envscaler','collector_cwd':args.checkout,'research_python':sys.executable,'research_options':json.dumps({'mode':'train','env_items_path':str(assets/'envs.json'),'task_items_path':str(assets/'tasks.json')}),'policy_url':'http://127.0.0.1:'+str(server.server_port)+'/v1','policy_model':'deterministic-fixture-policy','limit':2,'rollout_steps':4,'validation_fraction':0,'keep_winners_only':True}
try:
 client=TestClient(app)
 response=client.post('/api/environments/data/jobs',json=cfg);response.raise_for_status();run=response.json()['run_id']
 deadline=time.monotonic()+45
 while time.monotonic()<deadline:
  status=client.get('/api/environments/data/jobs/'+run).json()
  if not status['running'] and status['metrics']['status'] not in ('initializing','running'):break
  time.sleep(.1)
 assert status['metrics']['status']=='completed',status
 assert status['result']['counts']['train']==4,status
 rows=[json.loads(line) for line in Path(status['result']['train_path']).read_text().splitlines()]
 assert len(requests)==4 and all(row['environment_metadata']['reward']==1 for row in rows)
 report={'profile':'envscaler','upstream_sdk':'real released Python code, downloaded to /tmp','environment_data':'synthetic counter fixture, not released task corpus','policy':'deterministic local HTTP fixture, not a trained model','flow':'API launch -> isolated probe -> subprocess SDK collection -> upstream final-state evaluator -> portable SFT -> library preview','status':status['metrics']['status'],'policy_requests':len(requests),'train_rows':len(rows),'episode_rewards':[1,1],'reference_checklist_exposed':False,'library_record_preview':client.get('/api/environments/data/jobs/'+run+'/records/0').status_code,'workdir':str(work)}
 Path(args.report).write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
finally:
 processes.shutdown();server.shutdown();server.server_close()
