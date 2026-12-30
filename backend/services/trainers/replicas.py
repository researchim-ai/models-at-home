"""Synchronous data parallelism for the native fixed-batch GRPO loop."""

from collections import defaultdict


def validate_config(cfg):
    if (
        cfg['stage'] != 'grpo'
        or cfg['grpo_algorithm'] != 'grpo'
        or cfg['training_backend'] not in ('models_at_home', 'models-at-home')
        or cfg['tuning_method'] != 'lora'
        or cfg.get('parallel_mode') != 'single'
        or cfg.get('policy_rollout_gpu') is not None
        or cfg.get('mixed_precision') not in ('no', 'bf16')
        or cfg.get('optimizer') != 'adamw'
    ):
        raise ValueError('Each rank needs native GRPO, LoRA, AdamW, BF16 or FP32 and local generation')
    if cfg.get('policy_patience') or cfg.get('policy_token_budget') or cfg.get('resume_from_checkpoint'):
        raise ValueError('Use a fixed step plan without rank-local stop conditions or resume')
    groups = cfg['grpo_prompt_batch_size']
    if groups * cfg['grpo_group_size'] != cfg['grpo_train_batch_size'] * cfg['gradient_accumulation']:
        raise ValueError('Each rank must consume all generated groups in one update')
    if cfg['grpo_max_prompts'] < groups * cfg['max_steps']:
        raise ValueError('Increase the prompt budget to cover all updates')


def shard_order(trainer, rank, world):
    buckets = defaultdict(list)
    for i in trainer.order:
        name = (
            trainer.data[i]['metadata']['task_name'] if trainer.config.get('policy_curriculum') else ''
        )
        buckets[name].append(i)
    if any(len(bucket) < world for bucket in buckets.values()):
        raise ValueError('Every adaptive category needs at least one task per rank')
    return [i for bucket in buckets.values() for i in bucket[rank::world]]


class Replicas:
    def __init__(self, trainer):
        import torch.distributed as dist

        self.dist = dist
        self.device = 'cpu' if dist.get_backend() == 'gloo' else trainer.device
        self.rank, self.world = dist.get_rank(), dist.get_world_size()
        self.params = [p for p in trainer.model.parameters() if p.requires_grad]
        if trainer.rl.dynamic_sampling:
            raise ValueError('Replica training requires fixed sampling')
        self.check_same(trainer, trainer.signature)
        for parameter in self.params:
            tensor = parameter.detach().to(self.device)
            dist.broadcast(tensor, 0)
            parameter.detach().copy_(tensor)
        trainer.order = shard_order(trainer, self.rank, self.world)
        trainer.__dict__.pop('curriculum', None)
        trainer.torch.manual_seed(trainer.seed + self.rank)
        trainer.metrics.update(world_size=self.world, rank=self.rank, local_examples=len(trainer.order))

    def check_same(self, trainer, signature):
        torch = trainer.torch
        local = torch.tensor(list(bytes.fromhex(signature)), dtype=torch.uint8, device=self.device)
        peers = [torch.empty_like(local) for _ in range(self.world)]
        self.dist.all_gather(peers, local)
        if any(not torch.equal(local, peer) for peer in peers):
            raise ValueError('Replica mismatch: check settings, dataset, runtime and model files')

    def reduce(self, trainer):
        """One packed reduction before clipping. Weight by number of actions for token means."""
        torch = trainer.torch
        items = trainer.buffer.items
        count = (
            sum(float(item.action_mask.sum()) for item in items)
            if trainer.rl.token_level_loss
            else len(items)
        )
        info = torch.tensor(
            [
                count,
                sum(float(item.returns) for item in items),
                len(items),
                *[int(p.grad is not None) for p in self.params],
            ],
            device=self.device,
            dtype=torch.float32,
        )
        self.dist.all_reduce(info)
        total, reward, n, *active = info.tolist()
        if total <= 0 or any(v not in (0, self.world) for v in active):
            raise ValueError('Invalid or divergent trainable parameter sets across ranks')
        grads = [p.grad for p in self.params if p.grad is not None]
        if not grads:
            raise ValueError('No gradients on any rank')
        packed = torch.cat([g.reshape(-1).float() for g in grads]).mul_(count / total)
        packed = packed.to(self.device)
        self.dist.all_reduce(packed)
        for grad, value in zip(grads, packed.split([g.numel() for g in grads]), strict=True):
            grad.copy_(value.view_as(grad))
        trainer.metrics.metrics.update(global_reward=reward / n, global_batch=int(n))
