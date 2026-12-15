"""One-step offline control for Native VLA. Critics are training-only modules."""
from copy import deepcopy
import torch
from torch import nn
from torch.nn import functional as F

from backend.services.vla_model import ActionPolicy


def expectile(residual, tau):
    return (torch.where(residual >= 0, tau, 1 - tau) * residual.square()).mean()


def conservative_gap(q, actions):
    return (q.logsumexp(-1) - q.gather(1, actions[:, None]).squeeze(1)).mean()


class OfflineControl(nn.Module):
    """Independent twin Q networks. Only the actor is required for inference."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.method = cfg['offline_method']
        self.discrete = cfg['action_type'] == 'discrete'
        critic = dict(cfg)
        if not self.discrete:
            critic.update(action_dim=1, state_dim=cfg['state_dim'] + cfg['action_dim'])
        self.q = nn.ModuleList(ActionPolicy(critic) for _ in range(2))
        from backend.services.vision_components import initialize
        for critic_model in self.q:
            initialize(critic_model, cfg)
        self.target = deepcopy(self.q).requires_grad_(False).eval()
        if self.method == 'iql':
            self.value = ActionPolicy(dict(cfg, action_dim=1))
            initialize(self.value, cfg)

    @torch.no_grad()
    def sync(self):
        for target, online in zip(self.target.parameters(), self.q.parameters(), strict=True):
            target.lerp_(online, self.cfg['target_tau'])

    def loss(self, actor, inputs, states, actions, rows, prepare):
        cfg = self.cfg
        a = actions[:, 0]
        logits = actor(inputs, states)[:, 0].float()
        q_states = states if self.discrete else torch.cat((states, a), -1)
        qs = [net(inputs, q_states)[:, 0].float() for net in self.q]
        index = a[:, None] if self.discrete else torch.zeros_like(a[:, :1], dtype=torch.long)

        def selected(q):
            return q.gather(1, index).squeeze(1)

        with torch.no_grad():
            future = states.new_zeros(len(rows))
            active = [i for i, row in enumerate(rows) if not row['done']]
            if active:
                obs, state, _, _ = prepare([rows[i]['next'] for i in active])
                if self.method == 'iql':
                    bootstrap = self.value(obs, state)[:, 0, 0].float()
                else:
                    next_q = torch.minimum(*(net(obs, state)[:, 0].float() for net in self.target))
                    if self.method == 'awac':
                        bootstrap = (actor(obs, state)[:, 0].float().softmax(-1) * next_q).sum(-1)
                    else:
                        bootstrap = next_q.amax(-1)
                future[active] = bootstrap
            target = states.new_tensor([row['reward'] for row in rows]) + cfg['discount'] * future

        critic = sum(F.mse_loss(selected(q), target) for q in qs) * .5
        if self.method == 'cql':
            # Discrete CQL(H) with a greedy policy distilled into the standard deployment head.
            gap = sum(conservative_gap(q, a) for q in qs) * .5
            greedy = torch.minimum(*qs).detach().argmax(-1)
            policy = F.cross_entropy(logits, greedy)
            return critic + cfg['cql_alpha'] * gap + policy, (critic, policy, gap)

        value_loss = logits.new_zeros(())
        if self.method == 'iql':
            with torch.no_grad():
                q_data = torch.minimum(*(selected(net(inputs, q_states)[:, 0].float()) for net in self.target))
            residual = q_data - self.value(inputs, states)[:, 0, 0].float()
            value_loss = expectile(residual, cfg['iql_expectile'])
            advantage = residual.detach()
        else:
            # Exact categorical policy expectation instead of sampling a baseline.
            q = torch.minimum(*qs).detach()
            advantage = selected(q) - (logits.detach().softmax(-1) * q).sum(-1)
        weights = (advantage / cfg['adv_temperature']).clamp(-20, 4.60517).exp()
        nll = (F.cross_entropy(logits, a, reduction='none') if self.discrete
               else .5 * (logits - a).square().sum(-1))  # unit Gaussian in normalized coordinates
        policy = (weights * nll).mean()
        return critic + value_loss + policy, (critic, policy, advantage.mean())
