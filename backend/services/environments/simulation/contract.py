import math
import numpy as np
from PIL import Image


def space(value):
    if not isinstance(value,dict):raise ValueError('action_space must be an object')
    if value.get('type')=='discrete':
        n=value.get('n')
        if type(n) is not int or not 1<=n<=256:raise ValueError('Discrete action space needs n in 1..256')
        return {'type':'discrete','n':n}
    if value.get('type')=='continuous':
        low,high=value.get('low'),value.get('high')
        if not isinstance(low,list) or not isinstance(high,list) or not 1<=len(low)==len(high)<=64:raise ValueError('Continuous bounds must be 1..64 matching coordinates')
        if any(type(x) not in (int,float) or not math.isfinite(x) or abs(x)>1e30 for x in low+high) or any(a>=b for a,b in zip(low,high)):raise ValueError('Action bounds must be finite, ordered float32 coordinates')
        return {'type':'continuous','low':low,'high':high}
    raise ValueError('Supported actions: Discrete(start=0) or bounded one-dimensional Box')


def valid_action(action,spec):
    if spec['type']=='discrete':
        if type(action) is not int or not 0<=action<spec['n']:raise ValueError('Action outside discrete space')
    else:
        if not isinstance(action,list) or len(action)!=len(spec['low']) or any(type(x) not in (int,float) or not math.isfinite(x) or not a<=x<=b for x,a,b in zip(action,spec['low'],spec['high'])):raise ValueError('Action outside continuous bounds')
    return action


def observation(frame,state,expert=None):
    if not isinstance(frame,Image.Image):
        array=np.asarray(frame)
        if array.ndim!=3 or array.shape[2]!=3 or array.dtype!=np.uint8:raise ValueError('render() must return an RGB uint8 array')
        frame=Image.fromarray(array)
    if not 1<=frame.width<=2048 or not 1<=frame.height<=2048:raise ValueError('Frame dimensions must be 1..2048')
    if not isinstance(state,list) or len(state)>256 or any(type(x) not in (int,float) or not math.isfinite(x) or abs(x)>1e30 for x in state):raise ValueError('State must be a finite vector with at most 256 coordinates')
    return {'frame':frame.convert('RGB').copy(),'state':state,'expert_action':expert}
