"""Real Studio API/queue/stop checks using installed official SDKs and a fixture endpoint.

Run after installing the agent runtimes under --root. This is integration QA,
not a model-quality or official leaderboard evaluation.
"""
import argparse,json,os,socket,subprocess,sys,threading,time
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))

def main():
 import requests
 from backend.routes.lab import AgentBenchmarkRequest
 parser=argparse.ArgumentParser();parser.add_argument('--root',required=True);parser.add_argument('--report',required=True);a=parser.parse_args();root=Path(a.root)
 class Endpoint(BaseHTTPRequestHandler):
  def send(self,value):self.send_response(200);self.send_header('Content-Type','application/json');self.end_headers();self.wfile.write(json.dumps(value).encode())
  def do_GET(self):self.send({'data':[{'id':'fixture-agent'},{'id':'fixture-user'}]})
  def do_POST(self):
   body=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
   arc=any('integer grid' in str(m.get('content')) for m in body.get('messages',[]))
   text='{"action":"ACTION1"}' if arc else '###STOP###' if 'user' in body.get('model','') else 'I cannot complete the requested task.'
   self.send({'id':'chatcmpl-fixture','object':'chat.completion','created':1,'model':'gpt-4.1-nano','choices':[{'index':0,'message':{'role':'assistant','content':text},'finish_reason':'stop'}],'usage':{'prompt_tokens':10,'completion_tokens':10,'total_tokens':20}})
  def log_message(self,*a):pass
 model=ThreadingHTTPServer(('127.0.0.1',0),Endpoint);threading.Thread(target=model.serve_forever,daemon=True).start();url=f'http://127.0.0.1:{model.server_port}/v1'
 with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
 env={**os.environ,'MODELS_AT_HOME_ROOT':str(root),'MAH_API_TOKEN':'agent-smoke','MAH_LAB_PYTHON':sys.executable,'PYTHONPATH':str(ROOT)+os.pathsep+str(ROOT/'models-at-home')}
 log=(root/'api-smoke.log').open('w');process=subprocess.Popen([sys.executable,'-m','uvicorn','backend.api:app','--host','127.0.0.1','--port',str(port)],cwd=ROOT,env=env,stdout=log,stderr=log)
 session=requests.Session();session.headers['X-Studio-Token']='agent-smoke';base=f'http://127.0.0.1:{port}/api';report={};ids=[]
 def call(method,path,**kw):
  r=session.request(method,base+path,timeout=30,**kw);r.raise_for_status();return r.json()
 def wait(identifier):
  deadline=time.monotonic()+180
  while time.monotonic()<deadline:
   j=call('GET','/lab/jobs/'+identifier)
   if not j['running'] and j['metrics']['status'] in ('completed','error','stopped'):
    assert j['metrics']['status']=='completed',j;return j
   time.sleep(.3)
  raise TimeoutError(identifier)
 try:
  deadline=time.monotonic()+40
  while time.monotonic()<deadline:
   try:call('GET','/system/health');break
   except requests.RequestException:time.sleep(.2)
  assert len(call('GET','/lab/agent-benchmarking/catalog')['benchmarks'])==4
  assert call('POST','/lab/agent-benchmarking/models',json={'url':url})['models']==['fixture-agent','fixture-user']
  for bench in ('arc_agi_3','tau_bench_20'):
   c=AgentBenchmarkRequest(benchmark=bench,policy_url=url,policy_model='fixture-agent',user_url=url,user_model='fixture-user',tau_domain='retail',language='en',limit=1,max_steps=2,task_timeout_seconds=60,timeout_seconds=240).model_dump()
   pre=call('POST','/lab/agent-benchmarking/preflight',json=c);assert pre['ready'],pre
   identifier=call('POST','/lab/agent-benchmarking/start',json=c)['run_id'];ids.append(identifier);job=wait(identifier)
   logs=call('GET',f'/training/runs/{identifier}/logs?lines=100');assert logs['stdout'] or logs['stderr']
   trace=call('GET',f'/lab/benchmarking/{identifier}/traces?limit=100');assert trace['meta']['count']>0
   if bench=='arc_agi_3':
    row=next(r for r in trace['rows'] if r['event']=='agent_step');record=call('GET',f"/lab/benchmarking/{identifier}/trace-record?offset={row['offset']}");assert record['sample']['visible_frame']['grid']
   report[bench]={'run_id':identifier,'metrics':job['result']['metrics'],'trace_events':trace['meta']['count']}
  queued=call('POST','/lab/queue',json={'kind':'agent_benchmark','payload':{**c,'benchmark':'arc_agi_3'},'name':'Agent SDK queue smoke','resource':'cpu','memory_gib':1})
  call('PUT','/lab/queue',json={'enabled':True});deadline=time.monotonic()+120
  while time.monotonic()<deadline:
   item=next(x for x in call('GET','/lab/queue')['entries'] if x['id']==queued['id'])
   if item['status'] in ('completed','error','interrupted'):break
   time.sleep(.3)
  assert item['status']=='completed',item;report['queue']=item['status'];call('PUT','/lab/queue',json={'enabled':False})
  identifier=call('POST','/lab/agent-benchmarking/start',json={**c,'benchmark':'arc_agi_3','max_steps':1000})['run_id'];ids.append(identifier)
  deadline=time.monotonic()+20
  while time.monotonic()<deadline:
   j=call('GET','/lab/jobs/'+identifier)
   if j['metrics'].get('phase')=='official_agent_harness':break
   time.sleep(.2)
  call('POST',f'/lab/jobs/{identifier}/stop');j=call('GET','/lab/jobs/'+identifier);assert not j['running'];report['stop']=j['metrics']['status']
  report.update(success=True,root=str(root),limits=['Fixture policy endpoint, not model quality','Public ARC game and one real tau text simulation','No complete Terminal-Bench/SWE public GPU/image suite run in this smoke'])
  Path(a.report).write_text(json.dumps(report,indent=2));print(json.dumps({'success':True,'report':a.report}))
 finally:
  try:call('PUT','/lab/queue',json={'enabled':False})
  except Exception:pass
  for identifier in ids:
   try:
    if call('GET','/lab/jobs/'+identifier)['running']:call('POST',f'/lab/jobs/{identifier}/stop')
   except Exception:pass
  process.terminate()
  try:process.wait(timeout=15)
  except subprocess.TimeoutExpired:process.kill();process.wait()
  model.shutdown();log.close()

if __name__=='__main__':main()
