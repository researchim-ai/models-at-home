import numpy as np
from .contract import observation, space


class Gym:
    def __init__(self,c):
        try:import gymnasium as gym
        except ImportError as exc:raise ValueError('Install gymnasium[classic-control] in the backend Python to use Gymnasium') from exc
        self.env=gym.make(c['env_id'],render_mode='rgb_array')
        try:
            s=self.env.action_space
            if isinstance(s,gym.spaces.Discrete) and s.start==0:self.action_space=space({'type':'discrete','n':int(s.n)})
            elif isinstance(s,gym.spaces.Box) and len(s.shape)==1:self.action_space=space({'type':'continuous','low':s.low.tolist(),'high':s.high.tolist()})
            else:raise ValueError('Use an HTTP adapter for composite/unbounded action spaces')
        except BaseException:self.env.close();raise
    def observe(self,value):
        a=np.asarray(value)
        if a.dtype.kind not in 'fiu' or a.ndim>1:raise ValueError('Gym observation must be a scalar or vector; use HTTP for structured observations')
        return observation(self.env.render(),a.astype(float).reshape(-1).tolist())
    def reset(self,seed):
        value,_=self.env.reset(seed=seed);return self.observe(value)
    def step(self,action):
        value,reward,terminated,truncated,_=self.env.step(np.asarray(action,dtype=self.env.action_space.dtype) if isinstance(action,list) else action)
        return self.observe(value),float(reward),bool(terminated),bool(truncated)
    def close(self):self.env.close()
