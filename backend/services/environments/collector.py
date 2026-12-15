"""Bounded collection, explicit terminal boundaries, episode-level train/validation split."""
import json
import math
from pathlib import Path
import shutil
import time
import numpy as np
from backend.paths import atomic_json
from .adapters import create,valid_action


def probe(c):
    env=create(c)
    try:
        obs=env.reset(c['seed'])
        if c['policy'] == 'ngu':
            from .ngu import check_space
            check_space(env.action_space, len(obs['state']))
        if c['policy']=='expert':
            if obs['expert_action'] is None:raise ValueError('Expert policy requires expert_action in observations')
            valid_action(obs['expert_action'],env.action_space)
        return {'ready':True,'action_space':env.action_space,'state_dim':len(obs['state']),'frame_size':list(obs['frame'].size),'note':'Reset and render validated; no rollout collected'}
    finally:env.close()


def collect(c,output,metrics,cancelled=lambda:False):
    metrics=Path(metrics)
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    estimate=(c['episodes']*(c['max_steps']+1)*(c['image_size']**2*3+4096))*1.2
    if estimate>shutil.disk_usage(output).free*.85:raise ValueError('Not enough disk space for the requested collection; reduce episodes, steps or resolution')
    env=create(c);rng=np.random.default_rng(c['seed']);started=time.monotonic()
    total=0;episode_count=0;returns=[];spec=None;state_dim=None
    val_count=max(1,int(math.ceil(c['episodes']*c['validation_fraction']))) if c['validation_fraction'] else 0
    train_count=c['episodes']-val_count
    paths={name:output/f'{name}.jsonl' for name in ('world_train','world_val','vla_train','vla_val')}
    agent = selection = None
    exploration = {}
    bonuses = []
    grid_wins = 0
    successes=[]
    handles={}
    try:
        for key,path in paths.items():handles[key]=path.open('x',encoding='utf-8')
        for ep in range(c['episodes']):
            if cancelled():break
            obs=env.reset((c['seed']+ep)%2**32)
            if spec is None:spec=env.action_space;state_dim=len(obs['state'])
            if env.action_space!=spec or len(obs['state'])!=state_dim:raise ValueError('Environment action/state dimensions changed between episodes')
            if c['policy'] == 'ngu':
                if agent is None:
                    from .ngu import Agent, GridSelection, check_space
                    if c['adapter'] == 'grid':
                        selection = GridSelection()
                    check_space(spec, state_dim)
                    agent = Agent(state_dim, spec['n'], c['seed'], c.get('ngu_beta', .3))
                agent.reset(obs['state'], c['max_steps'], ep, training=ep < train_count)
            eid=f'{output.name}-{ep:06d}';frames=[];states=[];actions=[];rewards=[];dones=[];terminateds=[];truncateds=[]
            def save_observation(value):
                if len(value['state'])!=state_dim:raise ValueError('State dimension changed during collection')
                relative=f'frames/{eid}/{len(frames):06d}.png';path=output/relative;path.parent.mkdir(parents=True,exist_ok=True)
                value['frame'].resize((c['image_size'],c['image_size'])).save(path)
                frames.append(relative);states.append(value['state'])
            save_observation(obs)
            for step in range(c['max_steps']):
                if cancelled():break
                if agent is not None:
                    action = agent.act()
                elif c['policy']=='random':
                    action=int(rng.integers(spec['n'])) if spec['type']=='discrete' else rng.uniform(spec['low'],spec['high']).tolist()
                else:
                    action=obs['expert_action']
                    if action is None:raise ValueError('Expert policy requires expert_action in every observation')
                valid_action(action,spec)
                obs,reward,terminated,truncated=env.step(action)
                if type(reward) not in (int,float) or not math.isfinite(reward) or abs(reward)>1e30:raise ValueError('Reward must be a finite float32 number')
                truncated=truncated or (step+1==c['max_steps'] and not terminated)
                actions.append(action);rewards.append(float(reward));terminateds.append(terminated);truncateds.append(truncated);dones.append(terminated or truncated)
                save_observation(obs);total+=1
                if agent is not None:
                    agent.observe(action, obs['state'], reward, terminated)
                if dones[-1]:break
            if agent is not None and cancelled():
                break
            if actions:
                if cancelled() and not dones[-1]:dones[-1]=True;truncateds[-1]=True
                split='train' if ep<train_count else 'val'
                episode={'episode_id':eid,'frames':frames,'actions':actions,'rewards':rewards,'dones':dones,'terminated':terminateds,'truncated':truncateds}
                if agent is not None:
                    if agent.training:
                        agent.learn(cancelled)
                    episode.update(ngu_beta=agent.beta, intrinsic_rewards=agent.intrinsic,
                                   training_rewards=agent.rewards)
                    bonuses.append(sum(agent.intrinsic) / len(actions))
                    if selection and ep < train_count:
                        from .simulation.grid import Grid
                        selection.consider(agent, Grid(), c['seed'], c['max_steps'], ep + 1,
                                           ep + 1 == train_count, cancelled)
                    validation = returns[train_count:] + [sum(rewards)] if ep >= train_count else []
                    exploration['ngu'] = dict(updates=agent.updates, loss=agent.loss,
                                              train_episodes=train_count, bonuses=bonuses,
                                              best_episode=selection.episode if selection else None,
                                              validation_return=sum(validation)/len(validation) if validation else None)
                    if selection and validation:
                        grid_wins += int(terminateds[-1])
                        exploration['ngu'].update(grid_wins=grid_wins, evaluated=len(validation))
                if hasattr(env, 'success'):
                    episode['success'] = env.success
                    successes.append(env.success)
                if state_dim:episode['states']=states
                handles['world_'+split].write(json.dumps(episode,allow_nan=False)+'\n')
                for index,action in enumerate(actions):
                    row={'episode_id':eid,'image':frames[index],'instruction':c['instruction'],'state':states[index],'actions':[action]}
                    # Bootstrap time limits, but never bootstrap true terminations.
                    row.update(reward=rewards[index],done=terminateds[index],truncated=truncateds[index],
                               next_image=frames[index+1],next_state=states[index+1])
                    handles['vla_'+split].write(json.dumps(row,allow_nan=False)+'\n')
                episode_count+=1;returns.append(sum(rewards))
                for handle in handles.values():handle.flush()
                atomic_json(metrics,dict(status='running',stage='environments',episodes=episode_count,total_episodes=c['episodes'],transitions=total,returns=returns,elapsed_seconds=time.monotonic()-started,**exploration))
    finally:
        for handle in handles.values():handle.close()
        env.close()
    result={'dataset_paths':{key:str(path) for key,path in paths.items()},'episodes':episode_count,'transitions':total,'returns':returns,'action_space':spec,'state_dim':state_dim,'image_size':c['image_size'],'policy':c['policy'],'seed':c['seed'],'stopped':cancelled(),
        'quality_note':'Random trajectories are exploration data, not expert demonstrations. Grid expert is only a toy shortest-path policy.'}
    if exploration:
        if agent.updates:
            checkpoint = output / 'ngu_policy.pt'
            agent.save(checkpoint)
            exploration['ngu']['checkpoint'] = str(checkpoint)
        result.update(**exploration, quality_note='NGU exploration data, not expert demonstrations. Validation uses a frozen greedy policy with beta=0.')
    if successes:
        result.update(successes=sum(successes), quality_note='Fetch success is measured at the last frame. Scripted trajectories can fail.')
    atomic_json(output/'manifest.json',{**result,'config':c,'format':'mah_environment_v1'})
    return result
