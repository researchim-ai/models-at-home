"""Single-process Never Give Up for small vector environments (Badia et al., 2020)."""
from copy import deepcopy
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def check_space(space, state_dim):
    if space['type'] != 'discrete' or not 2 <= space['n'] <= 256:
        raise ValueError('NGU requires 2–256 discrete actions. Try Grid or CartPole-v1.')
    if not 1 <= state_dim <= 256:
        raise ValueError('NGU requires a non-empty state vector with up to 256 coordinates.')


class Moments:
    """Merge a batch using Welford statistics without retaining past observations."""
    def __init__(self):
        self.count = self.mean = self.m2 = 0

    def add(self, mean, count=1, m2=0):
        delta = mean - self.mean
        self.count += count
        self.mean += delta * count / self.count
        self.m2 += m2 + delta ** 2 * count * (self.count - count) / self.count

    def multiplier(self, error):
        std = math.sqrt(self.m2 / max(1, self.count))
        return min(5., max(1., 1 + (error - self.mean) / max(std, 1e-8)))


class EpisodicMemory:
    def __init__(self, initial, horizon, distances):
        self.bank = initial.new_empty(horizon + 1, initial.numel())
        self.bank[0] = initial
        self.size = 1
        self.distances = distances

    def visit(self, embedding, training):
        squared = (self.bank[:self.size] - embedding).square().sum(-1)
        nearest = squared.topk(min(10, self.size), largest=False).values
        if training:
            self.distances.add(nearest.mean().item(), nearest.numel(),
                               (nearest - nearest.mean()).square().sum().item())
        scaled = (nearest / max(self.distances.mean, 1e-12) - .008).clamp_min(0)
        similarity = math.sqrt((.0001 / (scaled + .0001)).sum().item()) + .001
        self.bank[self.size] = embedding
        self.size += 1
        return 0. if similarity > 8 else 1 / similarity


def features(dim):
    return nn.Sequential(nn.Linear(dim, 64), nn.ReLU(), nn.Linear(64, 32))


class Curiosity(nn.Module):
    def __init__(self, dim, actions):
        super().__init__()
        self.encoder = features(dim)
        self.inverse = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, actions))
        self.random_target = features(dim).requires_grad_(False)
        self.predictor = features(dim)

    def errors(self, states):
        return (self.predictor(states) - self.random_target(states)).square().mean(-1)

    def loss(self, states, actions):
        z = self.encoder(states)
        logits = self.inverse(torch.cat((z[:-1], z[1:]), -1))
        return F.cross_entropy(logits, actions) + self.errors(states[1:]).mean()


class RecurrentQ(nn.Module):
    def __init__(self, dim, actions):
        super().__init__()
        # State, previous action, two previous rewards and policy ID.
        self.rnn = nn.GRU(dim + actions + 2 + 4, 64, batch_first=True)
        self.dim = dim
        self.trunk = nn.Sequential(nn.Linear(dim + 64, 64), nn.ReLU())
        self.value = nn.Linear(64, 4)
        self.advantage = nn.Linear(64, 4 * actions)

    def forward(self, inputs, hidden):
        h, hidden = self.rnn(inputs, hidden)
        # Separate heads keep large exploration targets out of the greedy head.
        z = self.trunk(torch.cat((inputs[..., :self.dim], h), -1))
        adv = self.advantage(z).unflatten(-1, (4, -1))
        q = self.value(z).unsqueeze(-1) + adv - adv.mean(-1, keepdim=True)
        return (q * inputs[..., -4:, None]).sum(-2), hidden


def transform(x):
    return x.sign() * ((1 + x.abs()).sqrt() - 1) + .001 * x


def inverse_transform(y):
    # Rationalized quadratic root avoids cancellation for small values.
    b = y.abs() + 1.001
    return y.sign() * ((2 * b / (1 + (1 + .004 * b).sqrt())).square() - 1)


@torch.no_grad()
def retrace(online, target, actions, rewards, discounts, mask):
    """Double Q, greedy target policy. For greedy matches min(1, pi/mu) = 1."""
    greedy = online.argmax(-1)
    bootstrap = target[:, 1:].gather(-1, greedy[:, 1:, None]).squeeze(-1)
    taken = target[:, :-1].gather(-1, actions.unsqueeze(-1)).squeeze(-1)
    coeff = .95 * (actions == greedy[:, :-1]) * mask
    result = torch.empty_like(rewards)
    correction = 0.
    for t in reversed(range(actions.shape[1])):
        result[:, t] = rewards[:, t] + discounts[:, t] * (bootstrap[:, t] + correction)
        correction = coeff[:, t] * (result[:, t] - taken[:, t])
    return result


class Agent:
    """Keep weights fixed within each episode, then train on short recurrent traces."""
    def __init__(self, dim, actions, seed, beta=.3):
        self.config = dict(dim=dim, actions=actions, seed=seed, beta=beta)
        self.rng = np.random.default_rng(seed)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.q = RecurrentQ(dim, actions)
            self.curiosity = Curiosity(dim, actions)
        self.target = deepcopy(self.q).requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.q.parameters(), lr=.001)
        self.aux = torch.optim.Adam(self.curiosity.parameters(), lr=.001)
        self.betas = [0., beta / (1 + math.exp(10)), beta / 2, beta]
        self.gammas = 1 - np.geomspace(.003, .01, 4)
        self.distances, self.errors = Moments(), Moments()
        self.replay, self.priorities = [], []
        self.updates = 0
        self.loss = None

    @staticmethod
    def state(values):
        x = torch.tensor(values, dtype=torch.float32)
        return x.sign() * x.abs().log1p()

    @torch.no_grad()
    def reset(self, state, horizon, episode=0, training=False):
        self.training = training
        # Interleave exploration with the pure task policy.
        self.index = (3, 0, 2, 0, 1, 0)[episode % 6] if training else 0
        self.beta = self.betas[self.index]
        x = self.state(state)
        self.memory = EpisodicMemory(self.curiosity.encoder(x), horizon, self.distances)
        self.hidden = torch.zeros(1, 1, 64)
        self.hidden_states, self.actions, self.rewards, self.intrinsic, self.terminals = [], [], [], [], []
        self.inputs = [torch.cat((x, torch.zeros(self.config['actions'] + 2), torch.eye(4)[self.index]))]

    @torch.no_grad()
    def act(self):
        self.hidden_states.append(self.hidden)
        q, self.hidden = self.q(self.inputs[-1][None, None], self.hidden)
        if self.training and self.rng.random() < (.15 if self.index == 0 else .4):
            return int(self.rng.integers(self.config['actions']))
        return q.argmax().item()

    @torch.no_grad()
    def observe(self, action, state, reward, terminated):
        x = self.state(state)
        episodic = self.memory.visit(self.curiosity.encoder(x), self.training)
        error = self.curiosity.errors(x).item()
        if self.training:
            self.errors.add(error)
        bonus = episodic * self.errors.multiplier(error)
        self.actions.append(action)
        self.intrinsic.append(bonus)
        self.rewards.append(reward + self.beta * bonus)
        self.terminals.append(terminated)
        previous = torch.zeros(self.config['actions'] + 2)
        previous[action] = 1
        previous[-2] = math.copysign(math.log1p(abs(reward)), reward)
        previous[-1] = math.log1p(bonus) / 5
        self.inputs.append(torch.cat((x, previous, self.inputs[0][-4:])))

    def learn(self, cancelled=lambda: False):
        if not self.training or not self.actions:
            return
        inputs = torch.stack(self.inputs)
        actions = torch.tensor(self.actions)
        rewards = torch.tensor(self.rewards, dtype=torch.float32)
        discounts = (~torch.tensor(self.terminals)).float() * float(self.gammas[self.index])
        self.aux.zero_grad(set_to_none=True)
        loss = self.curiosity.loss(inputs[:, :self.config['dim']], actions)
        loss.backward()
        nn.utils.clip_grad_norm_(self.curiosity.parameters(), 10, error_if_nonfinite=True)
        self.aux.step()
        # A time limit still allows bootstrapping from the final observation.
        priority = max(self.priorities, default=1.)
        for start in range(0, len(actions), 16):
            segment = slice(start, start + 16)
            self.replay.append((inputs[start:start+17], self.hidden_states[start],
                                actions[segment], rewards[segment], discounts[segment]))
            self.priorities.append(priority)
        for _ in range(math.ceil(len(actions) / 5)):
            if cancelled():
                break
            self.update()

    def update(self):
        prob = np.asarray(self.priorities) ** .6
        prob /= prob.sum()
        ids = self.rng.choice(len(prob), size=min(16, len(prob)), p=prob)
        weights = torch.tensor((prob.min() / prob[ids]) ** .4, dtype=torch.float32)
        sequences, hidden, actions, rewards, discounts = zip(*(self.replay[i] for i in ids))
        hidden = torch.cat(hidden, dim=1)
        lengths = torch.tensor(list(map(len, actions)))
        inputs, actions, rewards, discounts = (
            nn.utils.rnn.pad_sequence(batch, batch_first=True)
            for batch in (sequences, actions, rewards, discounts)
        )
        mask = torch.arange(actions.size(1)) < lengths[:, None]
        q, _ = self.q(inputs, hidden)
        target, _ = self.target(inputs, hidden)
        y = transform(retrace(q, inverse_transform(target), actions, rewards, discounts, mask))
        pred = q[:, :-1].gather(-1, actions.unsqueeze(-1)).squeeze(-1)
        losses = F.smooth_l1_loss(pred, y, reduction='none') * mask
        loss = (weights * losses.sum(1) / lengths).mean()
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 10, error_if_nonfinite=True)
        self.optimizer.step()
        self.loss = loss.item()
        self.updates += 1
        if self.updates % 25 == 0:
            self.target.load_state_dict(self.q.state_dict())
        td = (pred.detach() - y).abs() * mask
        priorities = .9 * td.amax(1) + .1 * td.sum(1) / lengths
        for i, value in zip(ids, priorities.tolist()):
            self.priorities[i] = value + 1e-5

    def save(self, path):
        torch.save(dict(config=self.config, q=self.q.state_dict(), curiosity=self.curiosity.state_dict(),
                        distances=vars(self.distances), errors=vars(self.errors)), path)

    @classmethod
    def load_policy(cls, path):
        data = torch.load(path, map_location='cpu', weights_only=True)
        agent = cls(**data['config'])
        agent.q.load_state_dict(data['q'])
        agent.target.load_state_dict(data['q'])
        agent.curiosity.load_state_dict(data['curiosity'])
        vars(agent.distances).update(data['distances'])
        vars(agent.errors).update(data['errors'])
        return agent


class GridSelection:
    """Compare frozen snapshots on the same initial training seeds, never on validation."""
    def __init__(self):
        self.best = None
        self.score = -math.inf
        self.episode = None

    def consider(self, agent, grid, seed, horizon, completed, last, cancelled=lambda: False):
        if completed % 16 and not last:
            return
        score = 0.
        count = min(completed, 8)
        for i in range(count):
            agent.reset(grid.reset((seed + i) % 2**32)['state'], horizon)
            for _ in range(horizon):
                if cancelled():
                    return
                action = agent.act()
                obs, reward, done, truncated = grid.step(action)
                agent.observe(action, obs['state'], reward, done)
                score += reward
                if done or truncated:
                    break
        if score / count > self.score:
            self.score = score / count
            self.episode = completed
            self.best = deepcopy((agent.q, agent.curiosity, agent.distances, agent.errors))
        if last:
            agent.q, agent.curiosity, agent.distances, agent.errors = self.best
