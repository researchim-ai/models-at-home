import base64
import io
import json
import urllib.request
from PIL import Image

from ..transport import NoRedirect
from .contract import observation, space


class Remote:
    def __init__(self,c):self.url=c['base_url'].rstrip('/');self.session=None;self.opener=urllib.request.build_opener(NoRedirect)
    def call(self,method,payload):
        req=urllib.request.Request(self.url+'/'+method,data=json.dumps(payload,allow_nan=False).encode(),headers={'Content-Type':'application/json'},method='POST')
        with self.opener.open(req,timeout=5) as response:body=response.read(8_000_001)
        if len(body)>8_000_000:raise ValueError('Environment response exceeds 8 MB')
        value=json.loads(body)
        if not isinstance(value,dict):raise ValueError('Environment response must be a JSON object')
        return value
    def observe(self,value):
        if not isinstance(value,dict):raise ValueError('Missing observation object')
        encoded=value.get('image_base64')
        if not isinstance(encoded,str):raise ValueError('observation.image_base64 must contain PNG/JPEG bytes encoded as base64')
        raw=base64.b64decode(encoded,validate=True)
        with Image.open(io.BytesIO(raw)) as image:
            if image.width>2048 or image.height>2048:raise ValueError('Remote frame exceeds 2048 pixels per side')
            image.load();return observation(image,value.get('state',[]),value.get('expert_action'))
    def reset(self,seed):
        self.close();value=self.call('reset',{'seed':seed});self.session=value.get('session_id')
        if not isinstance(self.session,str) or not 1<=len(self.session)<=256:raise ValueError('reset must return session_id')
        self.action_space=space(value.get('action_space'));return self.observe(value.get('observation'))
    def step(self,action):
        value=self.call('step',{'session_id':self.session,'action':action})
        if type(value.get('terminated')) is not bool or type(value.get('truncated')) is not bool:raise ValueError('step requires boolean terminated and truncated')
        return self.observe(value.get('observation')),value.get('reward'),value['terminated'],value['truncated']
    def close(self):
        if self.session:
            session,self.session=self.session,None
            self.call('close',{'session_id':session})
