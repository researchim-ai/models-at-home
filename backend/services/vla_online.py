"""On-policy updates after demonstrations, using the Studio GRPO loss on action trajectories."""

from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
import tempfile

from backend.services.environments.simulation.fetch import TASKS

INSTRUCTIONS = {'grid': 'Move the red dot to the green target.', **TASKS}


def simulator(cfg):
    name = cfg['online_env']
    if name == 'grid':
        from backend.services.environments.simulation.grid import Grid

        return Grid()
    if name not in TASKS:
        raise ValueError('Unknown simulator')
    from backend.services.environments.simulation.gymnasium import Gym

    return Gym({'env_id': name, 'image_size': cfg['image_size']})


def demonstrations(root, name, seed, *, episodes=None):
    from backend.services.environments.collector import collect

    if name not in INSTRUCTIONS:
        raise ValueError('Unknown simulator')
    base = Path(root) / 'datasets' / 'simulation'
    base.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix='vla-', dir=base))
    grid = name == 'grid'
    config = dict(
        adapter='grid' if grid else 'gymnasium',
        env_id=name,
        episodes=episodes if episodes is not None else (12 if grid else 4),
        max_steps=12 if grid else 32,
        policy='expert',
        instruction=INSTRUCTIONS[name],
        image_size=64,
        seed=seed,
        validation_fraction=0.25,
    )
    result = collect(config, output, output / 'progress.json')
    return dict(
        dataset_path=result['dataset_paths']['vla_train'],
        val_data_path=result['dataset_paths']['vla_val'],
        action_type='discrete' if grid else 'continuous',
        action_dim=4,
        state_dim=result['state_dim'],
        action_horizon=1,
        online_env=name,
        seed=seed,
        domain='simulation' if grid else 'robotics',
    )


def probe(cfg):
    with closing(simulator(cfg)) as env:
        obs = env.reset(cfg['seed'])
        space = env.action_space
        size = space['n'] if space['type'] == 'discrete' else len(space['low'])
        if (space['type'], size, len(obs['state'])) != (
            cfg['action_type'],
            cfg['action_dim'],
            cfg['state_dim'],
        ):
            raise ValueError('Simulator and policy dimensions differ')
    return INSTRUCTIONS[cfg['online_env']]


def distribution(predictions, stats, sigma):
    import torch

    if stats['action'] is None:
        return torch.distributions.Categorical(logits=predictions)
    # Same physical units as inference. Train on the sampled latent before clipping to actuator bounds.
    mean = predictions * predictions.new_tensor(stats['action']['std']) + predictions.new_tensor(
        stats['action']['mean']
    )
    return torch.distributions.Independent(torch.distributions.Normal(mean, sigma), 1)


def inputs_for(frames, states, cfg, device):
    import torch

    return (
        dict(
            images=torch.stack(frames).to(device),
            instructions=[INSTRUCTIONS[cfg['online_env']]] * len(frames),
        ),
        torch.stack(states).to(device),
    )


def distance(name, state):
    import math

    if name == 'grid':
        return 2 - state[0] - state[1]
    start = 0 if name == 'FetchReach-v4' else 3
    return 10 * math.dist(state[start : start + 3], state[-3:])


def episode(env, model, cfg, stats, device, seed, greedy):
    import numpy as np
    import torch

    frames, states, samples, previous, trajectory = [], [], [], [], []
    obs = env.reset(seed)
    start = distance(cfg['online_env'], obs['state'])
    total = 0.0
    with torch.no_grad():
        for _ in range(cfg['online_horizon']):
            frame = np.array(obs['frame'].resize((cfg['image_size'],) * 2), dtype=np.float32) / 255.0
            frames.append(torch.from_numpy(frame).permute(2, 0, 1))
            states.append(
                (torch.tensor(obs['state'], dtype=torch.float32) - torch.tensor(stats['state']['mean']))
                / torch.tensor(stats['state']['std'])
            )
            pred = model(*inputs_for(frames[-1:], states[-1:], cfg, device))[:, 0].float()
            dist = distribution(pred, stats, cfg['online_sigma'])
            sample = dist.mode if greedy else dist.sample()
            samples.append(sample)
            previous.append(dist.log_prob(sample))
            if cfg['action_type'] == 'discrete':
                action = int(sample.item())
            else:
                bounds = env.action_space
                action = np.clip(sample[0].cpu().numpy(), bounds['low'], bounds['high']).tolist()
            obs, reward, terminated, truncated = env.step(action)
            total += reward
            trajectory.append(dict(action=action, reward=reward))
            if terminated or truncated:
                break
    return SimpleNamespace(
        frames=frames,
        states=states,
        samples=torch.cat(samples),
        old=torch.cat(previous),
        total=total,
        score=total + start - distance(cfg['online_env'], obs['state']),
        success=bool(getattr(env, 'success', terminated)),
        trace=trajectory,
    )


def update(env, model, cfg, stats, device, step, metrics):
    import torch
    from homellm.training.rl.loss import GRPOLoss, compute_advantages

    # Compare independent samples on the same initial state. No expert_action enters the policy.
    model.eval()
    seed = (cfg['seed'] + 10000 + step) % (2**32)
    group = [episode(env, model, cfg, stats, device, seed, False) for _ in range(cfg['online_group'])]
    rewards = torch.tensor([e.score for e in group], device=device)
    tied = bool((rewards.max() == rewards.min()).item())
    advantages = torch.zeros_like(rewards) if tied else compute_advantages(rewards)
    objective = GRPOLoss()
    # Native VLA uses a dropout-free GRU. cuDNN saves backward buffers only in train mode.
    model.train()
    total_loss = rewards.new_zeros(())
    for e, advantage in () if tied else zip(group, advantages):
        prediction = model(*inputs_for(e.frames, e.states, cfg, device))[:, 0].float()
        current = distribution(prediction, stats, cfg['online_sigma']).log_prob(e.samples)[None]
        batch = SimpleNamespace(
            action_log_probs=e.old[None],
            action_mask=torch.ones_like(current),
            advantages=advantage.reshape(1, 1),
            log_probs_ref=None,
        )
        loss, _ = objective(current, batch, compact_metrics=True)
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite simulator policy loss')
        (loss / len(group)).backward()
        total_loss += loss.detach() / len(group)
    metrics.update(
        online_group_report=dict(
            seed=seed,
            step=step + 1,
            tied=tied,
            returns=[e.total for e in group],
            scores=rewards.tolist(),
            advantages=advantages.tolist(),
            successes=sum(e.success for e in group),
            trace=group[int(rewards.argmax())].trace,
        )
    )
    return total_loss


def evaluate(env, model, cfg, stats, device, step, metrics):
    model.eval()
    tests = [
        episode(env, model, cfg, stats, device, (cfg['seed'] + 2**31 + i) % 2**32, True)
        for i in range(cfg['online_eval'])
    ]
    row = dict(
        step=step,
        count=len(tests),
        success=sum(t.success for t in tests) / len(tests),
        mean_return=sum(t.total for t in tests) / len(tests),
    )
    if cfg.get('compare_initial'):
        row['episodes'] = [
            dict(seed=(cfg['seed'] + 2**31 + i) % 2**32, success=e.success, total=e.total, steps=len(e.frames))
            for i, e in enumerate(tests)
        ]
    history = metrics.metrics.get('online_evaluation', [])
    records = [r for r in history if r['step'] != step] + [row]
    metrics.update(online_evaluation=records[:1] + records[1:][-99:])
