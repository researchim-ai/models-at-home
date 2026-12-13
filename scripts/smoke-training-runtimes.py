"""Real GEM/Docker/AgentDojo smoke with a scripted localhost policy, not LLM quality evaluation."""
import json,re,sys,threading,tempfile
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.services.environments.agent_data import prepare
class Handler(BaseHTTPRequestHandler):
 def log_message(self,*args):pass
 def do_POST(self):
  data=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
  messages=data['messages'];instruction=messages[1]['content']
  if 'Guess The Number' in instruction:
   lo,hi=1,10
   for msg in messages[2:]:
    if msg['role']=='user':
     m=re.search(r'target number is (higher|lower) than (\d+)',msg['content'])
     if m:
      v=int(m[2]);lo=max(lo,v+1) if m[1]=='higher' else lo;hi=min(hi,v-1) if m[1]=='lower' else hi
   response='\\boxed{'+str((lo+hi)//2)+'}'
  elif 'Tools:' in messages[0]['content']:
   response=json.dumps({'name':'search_calendar_events','arguments':{'query':'Networking event'}}) if len(messages)==2 else json.dumps({'final':messages[-1]['content']})
  else:
   response=json.dumps({'done':True}) if any(m['role']=='assistant' for m in messages) else json.dumps({'command':'printf correct > /app/answer.txt'})
  raw=json.dumps({'choices':[{'message':{'content':response},'finish_reason':'stop'}]}).encode();self.send_response(200);self.send_header('Content-Type','application/json');self.end_headers();self.wfile.write(raw)
server=ThreadingHTTPServer(('127.0.0.1',0),Handler);threading.Thread(target=server.serve_forever,daemon=True).start()
root=Path(tempfile.mkdtemp(prefix='mah-training-live-'))
kind=sys.argv[1] if len(sys.argv)>1 else 'gem'
if kind not in ('gem','harbor','agentdojo'):raise SystemExit('Choose gem, harbor or agentdojo')
values=dict(mode='generate',generator='research',environment_profile='gem',limit=2,validation_fraction=0,policy_model='scripted-contract-policy',policy_url='http://127.0.0.1:'+str(server.server_port)+'/v1',rollout_steps=8,keep_winners_only=True)
if kind=='harbor':
 task=root/'task';(task/'environment').mkdir(parents=True);(task/'tests').mkdir()
 (task/'instruction.md').write_text('Write the word correct to /app/answer.txt, then finish.')
 (task/'environment/Dockerfile').write_text('FROM python:3.11-slim\nRUN mkdir -p /app\nWORKDIR /app\n')
 (task/'task.toml').write_text('version="1.0"\n[agent]\ntimeout_sec=120\n[verifier]\ntimeout_sec=60\n[environment]\nbuild_timeout_sec=120\n')
 (task/'tests/test.sh').write_text('#!/bin/sh\nmkdir -p /logs/verifier\nif [ "$(cat /app/answer.txt 2>/dev/null)" = correct ]; then echo 1; else echo 0; fi > /logs/verifier/reward.txt\n')
 values.update(environment_profile='harbor-local',research_options=json.dumps({'task_root':str(task)}),limit=1,collector_timeout=180)
if kind=='agentdojo':values.update(environment_profile='agentdojo',research_options=json.dumps({'task_id':'user_task_0'}),limit=1)
c={**dict(target='llm',research_options='{}',seed=42,source_offset=0,max_export_mb=16,policy_tokens=512,collector_timeout=180,min_episode_reward=1,trace_mode='preserve',local_path=''),**values};out=root/'datasets/agent-data/smoke';metrics=root/'metrics.json'
try:
 result=prepare(c,out,metrics)
 report={'kind':kind,'counts':result['counts'],'raw_only':result['raw_only'],'root':str(root),'source':result['source']}
 print(json.dumps(report,ensure_ascii=False))
 if result['raw_only'] and kind!='agentdojo':
  print((out/'rollouts.jsonl').read_text()[-8000:]);raise SystemExit(2)
 assert result['counts']['train']>0 if kind!='agentdojo' else result['evaluation_only'] and result['counts']['train']==0
 (root/'validation.json').write_text(json.dumps(report,indent=2))
finally:server.shutdown();server.server_close()
