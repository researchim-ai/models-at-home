"""Reference external simulator adapter. Run: python scripts/environment-http-demo.py --port 9001
Bind locally; no authentication. Add auth/isolation in your deployment before exposing remotely.
"""
import argparse
import base64
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import io
import json
from pathlib import Path
import sys
import threading
import time
import uuid
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.services.environments.adapters import Grid,valid_action


def handler():
    sessions={};lock=threading.Lock()
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*_):pass
        def do_POST(self):
            try:
                length=int(self.headers.get('Content-Length','0'))
                if not 0<length<=16000:raise ValueError('Invalid body size')
                value=json.loads(self.rfile.read(length))
                with lock:
                    for key,(_,t) in list(sessions.items()):
                        if time.monotonic()-t>300:sessions.pop(key)
                    if self.path=='/reset':
                        if len(sessions)>=32:raise ValueError('Session limit reached')
                        env=Grid();obs=env.reset(value['seed']);sid=uuid.uuid4().hex;sessions[sid]=(env,time.monotonic())
                        result={'session_id':sid,'action_space':env.action_space}
                    elif self.path=='/step':
                        sid=value['session_id'];env,_=sessions[sid]
                        obs,reward,terminated,truncated=env.step(valid_action(value['action'],env.action_space))
                        sessions[sid]=(env,time.monotonic());result={'reward':reward,'terminated':terminated,'truncated':truncated}
                    elif self.path=='/close':
                        sessions.pop(value['session_id'],None);self.respond(200,{'closed':True});return
                    else:self.respond(404,{'error':'Unknown endpoint'});return
                    image=io.BytesIO();obs['frame'].save(image,format='PNG')
                    result['observation']={'image_base64':base64.b64encode(image.getvalue()).decode(),'state':obs['state'],'expert_action':obs['expert_action']}
                self.respond(200,result)
            except (ValueError,KeyError,TypeError) as error:self.respond(400,{'error':str(error)})
        def respond(self,status,value):
            data=json.dumps(value,allow_nan=False).encode();self.send_response(status);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
    return Handler

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=9001);args=p.parse_args()
    server=ThreadingHTTPServer(('127.0.0.1',args.port),handler())
    print(f'Environment adapter ready: http://127.0.0.1:{server.server_port}',flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()
