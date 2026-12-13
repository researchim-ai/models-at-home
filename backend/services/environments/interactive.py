"""TextArena rollouts using visible observations and a baseline or OpenAI-compatible policy."""
import json
import math
import os
from pathlib import Path
import random
import re
import urllib.request
from .transport import NoRedirect


def model_action(c,observation,system='You are playing a text game. Use only the visible observation. Return one action in the format required by the game, without commentary.'):
    if len(observation.encode())>200_000:raise ValueError('Policy observation exceeds 200 KB; no silent context truncation')
    payload={'model':c['policy_model'],'messages':[{'role':'system','content':system},{'role':'user','content':observation}],'max_tokens':c['policy_tokens'],'temperature':0}
    headers={'Content-Type':'application/json'}
    token=os.environ.get('MAH_ENV_POLICY_TOKEN')
    if token:headers['Authorization']='Bearer '+token
    request=urllib.request.Request(c['policy_url'].rstrip('/')+'/chat/completions',data=json.dumps(payload).encode(),headers=headers,method='POST')
    with urllib.request.build_opener(NoRedirect).open(request,timeout=30) as response:body=response.read(1_000_001)
    if len(body)>1_000_000:raise ValueError('Policy response exceeds 1 MB')
    try:
        value=json.loads(body);choice=value['choices'][0];action=choice['message']['content']
        if choice.get('finish_reason')=='length':raise ValueError('Policy response hit its token limit; no incomplete action submitted')
        if not isinstance(action,str) or not action.strip() or len(action)>16000:raise ValueError('Policy must return a nonempty text action of at most 16,000 characters')
        return action
    except (KeyError,IndexError,TypeError,json.JSONDecodeError) as error:raise ValueError('Expected an OpenAI-compatible text chat completion') from error


def baseline_action(observation,rng):
    # Use only public legal moves, never env.state or hidden game information.
    tail=observation.rsplit('Available Moves:',1)
    if len(tail)!=2:raise ValueError('TicTacToe baseline needs visible Available Moves')
    moves=re.findall(r'\[(\d)\]',tail[1])
    if not moves:raise ValueError('No visible legal TicTacToe moves')
    return '['+rng.choice(moves)+']'


def rollouts(c,output,cancelled=lambda:False):
    try:import textarena as ta
    except ImportError as error:raise ValueError('TextArena unavailable; install requirements-environments.txt in the environment runtime') from error
    path=Path(output)/'rollouts.jsonl';rng=random.Random(c['seed'])
    with path.open('x',encoding='utf-8') as raw:
        for episode in range(c['limit']):
            if cancelled():break
            env=ta.make(env_id=c['textarena_game']);done=False;trajectories={};turns=0
            rewards=None;game_info=None
            try:
                env.reset(num_players=2,seed=(c['seed']+episode)%2**32)
                for turn in range(c['rollout_steps']):
                    if cancelled():break
                    player,observation=env.get_observation()
                    if not isinstance(observation,str):raise ValueError('TextArena must provide its wrapped string observation')
                    action=baseline_action(observation,rng) if c['policy_mode']=='baseline' else model_action(c,observation)
                    done,_=env.step(action=action);turns=turn+1
                    trajectories.setdefault(int(player),[]).extend([{'role':'user','content':observation},{'role':'assistant','content':action}])
                    if done:break
            finally:
                closed=env.close()
                if isinstance(closed,tuple) and len(closed)==2:rewards,game_info=closed
            if rewards is not None and not isinstance(rewards,dict):raise ValueError('TextArena returned unsupported rewards')
            if any(not isinstance(value,(int,float)) or not math.isfinite(float(value)) for value in (rewards or {}).values()):raise ValueError('Non-finite TextArena reward')
            identifier=f"textarena:{c['textarena_game']}:{c['seed']}:{episode}"
            rows=[]
            all_players=[]
            for player,messages in trajectories.items():
                reward=(rewards or {}).get(player)
                meta={'provider':'textarena','game':c['textarena_game'],'episode_id':identifier,'player':player,'reward':reward,'terminated':bool(done),'truncated':not done,'turns':turns,'policy':c['policy_mode'],'model':c['policy_model'] if c['policy_mode']=='model' else None}
                trajectory={'messages':messages,'environment_metadata':meta}
                all_players.append(trajectory)
                if c['keep_winners_only'] and (not done or reward is None or float(reward)<1.):continue
                rows.append(trajectory)
            raw.write(json.dumps({'episode_id':identifier,'trajectories':all_players,'terminated':bool(done),'truncated':not done},allow_nan=False)+'\n');raw.flush()
            yield {'episode_id':identifier,'trajectories':rows}
