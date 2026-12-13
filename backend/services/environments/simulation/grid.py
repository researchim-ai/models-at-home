import numpy as np
from PIL import Image, ImageDraw
from .contract import observation


class Grid:
    action_space={'type':'discrete','n':4}
    def reset(self,seed):
        self.position=np.random.default_rng(seed).integers(0,5,size=2).tolist()
        if self.position==[5,5]:self.position=[0,0]
        return self.observe()
    def observe(self):
        frame=Image.new('RGB',(96,96),'#f3f4f6');draw=ImageDraw.Draw(frame)
        for n in range(7):draw.line((n*16,0,n*16,96),fill='#d1d5db');draw.line((0,n*16,96,n*16),fill='#d1d5db')
        draw.rectangle((81,81,94,94),fill='#16a34a')
        x,y=self.position;draw.ellipse((x*16+3,y*16+3,x*16+13,y*16+13),fill='#d73535')
        return observation(frame,[x/5,y/5,1.,1.],1 if x<5 else 3)
    def step(self,action):
        dx,dy=[(-1,0),(1,0),(0,-1),(0,1)][action]
        self.position=[int(np.clip(self.position[0]+dx,0,5)),int(np.clip(self.position[1]+dy,0,5))]
        done=self.position==[5,5]
        return self.observe(),1. if done else -.01,done,False
    def close(self):pass
