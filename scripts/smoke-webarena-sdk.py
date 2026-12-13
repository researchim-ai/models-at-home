"""Real WebArena browser SDK, synthetic app/verifier, deterministic screenshot policy."""
import json,os,sys,tempfile,threading,time,shutil
from pathlib import Path
import argparse
parser=argparse.ArgumentParser(description='Smoke-check a real upstream SDK using synthetic tasks and a deterministic local HTTP policy; no trained model is exercised')
parser.add_argument('--checkout',required=True,help='Prepared upstream checkout (SDK source/dependencies required)')
parser.add_argument('--report',required=True,help='Output JSON report path')
args=parser.parse_args()
args.checkout=str(Path(args.checkout).expanduser().resolve())
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
repo=Path(__file__).resolve().parents[1];sys.path.insert(0,str(repo))
root=Path(tempfile.mkdtemp(prefix='mah-webarena-fixture-sdk-'));(root/'evaluation').mkdir(parents=True,exist_ok=True)
shutil.copyfile(Path(args.checkout)/'evaluation/vision_agents.py',root/'evaluation/vision_agents.py');shutil.copyfile(Path(args.checkout)/'evaluation/agents.py',root/'evaluation/agents.py')
app_dir=root/'apps/fixture';app_dir.mkdir(parents=True,exist_ok=True)
(app_dir/'real-tasks.json').write_text(json.dumps([{'id':'fixture-click','instruction':'Click the blue button.','difficulty':'easy','verify':'verify.py','split':'train'}]))
(app_dir/'verify.py').write_text('import requests\ndef verify(url):\n ok=requests.get(url+"/clicked",timeout=5).json()["clicked"]\n return ok,"Button state check"\n')
(app_dir/'server.py').write_text('''import argparse,json\nfrom http.server import BaseHTTPRequestHandler,ThreadingHTTPServer\np=argparse.ArgumentParser();p.add_argument("--port",type=int);args=p.parse_args();state={"clicked":False}\nclass Handler(BaseHTTPRequestHandler):\n def log_message(self,*args):pass\n def reply(self,data,kind="application/json"):\n  self.send_response(200);self.send_header("Content-Type",kind);self.end_headers();self.wfile.write(data)\n def do_GET(self):\n  if self.path=="/":self.reply(b'<html><body><button style="position:absolute;left:10px;top:10px;width:150px;height:80px;background:blue;color:white" onclick="fetch(\\'/clicked\\',{method:\\'POST\\'});this.style.background=\\'green\\'">Click me</button></body></html>',"text/html")\n  else:self.reply(json.dumps(state).encode())\n def do_POST(self):\n  state["clicked"]=self.path=="/clicked";self.reply(b"{}")\nThreadingHTTPServer(("127.0.0.1",args.port),Handler).serve_forever()\n''')
work=Path(tempfile.mkdtemp(prefix='mah-live-browser-'));os.environ['MODELS_AT_HOME_ROOT']=str(work/'workspace')
requests=[]
class Policy(BaseHTTPRequestHandler):
 def log_message(self,*args):pass
 def do_POST(self):
  data=json.loads(self.rfile.read(int(self.headers['Content-Length'])));requests.append(data)
  assert data['messages'][-1]['content'][-1]['type']=='image_url'
  turns=sum(m['role']=='assistant' for m in data['messages']);action={'done':True} if turns else {'type':'click','x':40,'y':40}
  reply=json.dumps({'choices':[{'message':{'content':json.dumps(action)},'finish_reason':'stop'}]}).encode();self.send_response(200);self.end_headers();self.wfile.write(reply)
server=ThreadingHTTPServer(('127.0.0.1',0),Policy);threading.Thread(target=server.serve_forever,daemon=True).start()
from fastapi.testclient import TestClient
from backend.api import app
from backend.services import processes
from PIL import Image
cfg={'mode':'generate','generator':'research','environment_profile':'webarena-infinity','collector_cwd':str(root),'research_python':sys.executable,'research_options':json.dumps({'web_app':'apps/fixture','difficulty':'easy'}),'policy_url':'http://127.0.0.1:'+str(server.server_port)+'/v1','policy_model':'deterministic-visual-fixture','target':'vlm','limit':1,'rollout_steps':4,'validation_fraction':0,'keep_winners_only':True}
try:
 client=TestClient(app);response=client.post('/api/environments/data/jobs',json=cfg);response.raise_for_status();run=response.json()['run_id']
 deadline=time.monotonic()+55
 while time.monotonic()<deadline:
  status=client.get('/api/environments/data/jobs/'+run).json()
  if not status['running'] and status['metrics']['status'] not in ('initializing','running'):break
  time.sleep(.1)
 if status['metrics']['status']!='completed':print(client.get('/api/environments/data/jobs/'+run+'/logs').text)
 assert status['metrics']['status']=='completed',status
 rows=[json.loads(line) for line in Path(status['result']['train_path']).read_text().splitlines()]
 assert len(rows)==2 and len(requests)==2 and all(row['environment_metadata']['reward']==1 for row in rows)
 assert rows[0]['source_group']==rows[1]['source_group'] and Image.open(rows[0]['image']).size==(1440,900)
 report={'profile':'webarena-infinity','upstream_sdk':'real VisionAgentBase / Playwright, downloaded official code','environment_data':'synthetic one-button web app and final-state verifier, not released Gmail tasks','policy':'deterministic local screenshot HTTP fixture, not a trained VLM','status':'completed','policy_requests':len(requests),'vlm_train_rows':len(rows),'episode_reward':1,'image_resolution':[1440,900],'live_browser':True,'workdir':str(work)}
 Path(args.report).write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
finally:processes.shutdown();server.shutdown();server.server_close()
