"""Behavior cloning for continuous action chunks or discrete action classes."""

import hashlib
import json
import random
from pathlib import Path


def signature(config):
    keys = (
        'architecture',
        'training_backend',
        'model_path',
        'action_type',
        'domain',
        'action_names',
        'discrete_names',
        'discrete_classes',
        'discrete_labels',
        'action_dim',
        'action_horizon',
        'state_dim',
        'model_blueprint_spec',
        'vision_image_size',
        'vision_patch_size',
        'byte_tokenizer_version',
        'hidden_dim',
        'image_size',
        'vision_grid',
        'max_instruction_bytes',
        'tuning_method',
        'mixed_precision',
        'batch_size',
        'gradient_accumulation',
        'learning_rate',
        'warmup_steps',
        'seq_len',
        'policy_camera_key',
        'policy_revision',
        'policy_train_expert_only',
        'act_pretrained_backbone',
        'act_dim_model',
        'act_encoder_layers',
        'freeze_vision_tower',
        'gradient_checkpointing',
        'lora_r',
        'lora_alpha',
        'lora_dropout',
        'lora_target_modules',
        'lora_modules_to_save',
        'min_pixels',
        'max_pixels',
    )
    payload = {key: config.get(key) for key in keys}
    if config.get('online_env'):
        if config.get('online_learning_rate') is not None:
            payload['online_learning_rate']=config['online_learning_rate']
        for key in ('online_env','online_after','online_horizon','online_group','online_eval','online_sigma'):
            payload[key] = config[key]
    if config.get('vision_component'):
        payload['vision_component'] = config['vision_component']
    if config.get('offline_method', 'bc') != 'bc':
        for key in ('offline_method','discount','target_tau','adv_temperature','iql_expectile','cql_alpha'):
            payload[key] = config[key]
    if config.get('seed', 42) != 42:
        payload['seed'] = config['seed']
    for key in ('data_path', 'val_data_path'):
        if config.get(key):
            digest = hashlib.sha256()
            with Path(config[key]).open('rb') as handle:
                for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
                    digest.update(chunk)
            payload[key] = digest.hexdigest()
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def update_weights(microbatches, external):
    """Match one large masked batch even when demonstrations have different horizons."""
    if external:
        # Standalone policies own their loss reductions and auxiliary objectives.
        return [1 / len(microbatches)] * len(microbatches)
    counts = [sum(len(row['actions']) for row in rows) for rows in microbatches]
    total = sum(counts)
    return [count / total for count in counts]


def action_loss(predictions, targets, mask, config):
    action_type = config['action_type']
    import torch.nn.functional as F

    if action_type == 'continuous':
        values = F.smooth_l1_loss(predictions.float(), targets, reduction='none').mean(-1)
    elif action_type == 'hybrid':
        dim = config['action_dim']
        values = F.smooth_l1_loss(
            predictions[..., :dim].float(), targets[..., :dim], reduction='none'
        ).mean(-1)
        offset = dim
        discrete = []
        for index, classes in enumerate(config['discrete_classes']):
            discrete.append(
                F.cross_entropy(
                    predictions[..., offset : offset + classes].float().transpose(1, 2),
                    targets[..., dim + index].long(),
                    reduction='none',
                )
            )
            offset += classes
        values = values + sum(discrete) / len(discrete)
    else:
        values = F.cross_entropy(predictions.float().transpose(1, 2), targets, reduction='none')
    return (values * mask).sum() / mask.sum().clamp(min=1)


def train(config, metrics):
    if config.get('online_env'):
        from contextlib import closing
        from backend.services.vla_online import simulator
        with closing(simulator(config)) as env:
            return _train(config,metrics,env)
    return _train(config,metrics,None)


def _train(config, metrics, env):
    import numpy as np
    import torch

    from backend.services.vla_data import Demonstrations, batch
    from backend.services.vla_model import create, restore_weights, save

    torch.set_num_threads(4)
    seed = config.get('seed', 42)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cuda = config['device'] != 'cpu' and torch.cuda.is_available()
    if config['device'] == 'cuda' and not cuda:
        raise ValueError('CUDA is unavailable')
    if config['architecture'] in ('vlm_action', 'openvla') and not cuda:
        raise ValueError('VLM action fine-tuning requires CUDA')
    device = 'cuda' if cuda else 'cpu'
    if cuda and config['mixed_precision'] == 'bf16' and not torch.cuda.is_bf16_supported():
        raise ValueError('Selected GPU does not support bf16')
    metrics.update(
        status='loading_dataset',
        stage='vla_sft',
        policy_format='mah_vla_v1',
        device=device,
        effective_precision=config['mixed_precision'] if cuda else 'float32',
    )
    data = Demonstrations(config['data_path'], config)
    validation = Demonstrations(config['val_data_path'], config) if config.get('val_data_path') else None
    if max(len(row['actions']) for row in data.rows) < config['action_horizon']:
        raise ValueError(
            'No training targets for the full action horizon; reduce action_horizon or supply full chunks'
        )
    from backend.services.vla_policy_runtime import (
        extra_statistics,
        standalone,
        validate_rows,
    )

    external = standalone(config)
    if external:
        validate_rows(data, config)
        if validation:
            validate_rows(validation, config)
    stats, fingerprint = (
        extra_statistics(data, data.statistics(), config) if external else data.statistics(),
        signature(config),
    )
    metrics.update(status='loading_model')
    model, processor = create(config)
    from backend.services.vision_components import initialize
    initialize(model, config)
    model.to(device)
    if config['mixed_precision'] == 'fp16':
        for parameter in model.parameters():
            if parameter.requires_grad:
                parameter.data = parameter.data.float()
    from backend.services.research_signals import RuntimeSignals

    observer = (
        RuntimeSignals(model.research_core.graph, config['model_blueprint_spec'])
        if config.get('research_diagnostics') and hasattr(model, 'research_core')
        else None
    )
    offline = None
    parameters = [p for p in model.parameters() if p.requires_grad]
    if config.get('offline_method', 'bc') != 'bc':
        from backend.services.vla_offline import OfflineControl
        offline = OfflineControl(config).to(device)
        parameters.extend(p for p in offline.parameters() if p.requires_grad)
    metrics.update(offline_method=config.get('offline_method', 'bc'))
    optimizer = torch.optim.AdamW(parameters, lr=config['learning_rate'])

    def schedule(step):
        if step < config['warmup_steps']:
            return step / max(1, config['warmup_steps'])
        end = config['max_steps']
        if env is not None and config.get('online_learning_rate') is not None:
            # Give GRPO its own cosine decay instead of starting in the tail of BC.
            boundary = config['online_after']
            if step >= boundary:
                ratio = (step - boundary) / (end - boundary)
                return config['online_learning_rate'] / config['learning_rate'] * .5 * (1 + np.cos(np.pi * min(1, ratio)))
            end = boundary
        ratio = (step - config['warmup_steps']) / max(1, end - config['warmup_steps'])
        return 0.5 * (1 + np.cos(np.pi * min(1, ratio)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    scaler = torch.amp.GradScaler('cuda', enabled=cuda and config['mixed_precision'] == 'fp16')
    step = cursor = 0
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(data), generator=generator).tolist()
    if config.get('resume_from_checkpoint'):
        directory = Path(config['resume_from_checkpoint'])
        state = torch.load(directory / 'training_state.pt', map_location='cpu', weights_only=False)
        if state['signature'] != fingerprint or state['format'] != 'mah_vla_training_v1':
            raise ValueError('VLA checkpoint data/model/optimizer configuration changed')
        restore_weights(model, directory)
        if offline is not None:
            offline.load_state_dict(state['offline'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        scaler.load_state_dict(state['scaler'])
        stats = state['statistics']
        step, cursor, order = state['step'], state['cursor'], state['order']
        if env is not None:
            metrics.update(online_evaluation=state.get('online_evaluation',[]))
        generator.set_state(state['generator'])
        random.setstate(state['python_rng'])
        torch.set_rng_state(state['torch_rng'])
        if cuda:
            torch.cuda.set_rng_state_all(state['cuda_rng'])
        for group, base in zip(optimizer.param_groups, scheduler.base_lrs):
            group['lr'] = base * schedule(step)
        if step >= config['max_steps']:
            raise ValueError('Checkpoint reached max_steps; extend the training plan')
    from contextlib import nullcontext

    def amp():
        return (
            torch.autocast(
                'cuda', dtype=torch.bfloat16 if config['mixed_precision'] == 'bf16' else torch.float16
            )
            if cuda and config['mixed_precision'] != 'no'
            else nullcontext()
        )

    def prepare(rows):
        inputs, states, targets, mask = (
            model.prepare(rows, config, stats) if external else batch(rows, config, stats, processor)
        )
        inputs = {
            key: value.to(device) if isinstance(value, torch.Tensor) else value
            for key, value in inputs.items()
        }
        return inputs, states.to(device), targets.to(device), mask.to(device)

    def checkpoint(directory, final=False):
        save(directory, model, processor, stats, config)
        if not final:
            torch.save(
                {
                    'format': 'mah_vla_training_v1',
                    'signature': fingerprint,
                    'step': step,
                    'cursor': cursor,
                    'order': order,
                    'generator': generator.get_state(),
                    'statistics': stats,
                    **({'online_evaluation': metrics.metrics.get('online_evaluation',[])} if env is not None else {}),
                    'optimizer': optimizer.state_dict(),
                    **({'offline': offline.state_dict()} if offline is not None else {}),
                    'scheduler': scheduler.state_dict(),
                    'scaler': scaler.state_dict(),
                    'torch_rng': torch.get_rng_state(),
                    'cuda_rng': torch.cuda.get_rng_state_all() if cuda else [],
                    'python_rng': random.getstate(),
                },
                directory / 'training_state.pt',
            )
            from backend.paths import atomic_json

            atomic_json(directory / 'complete.json', {'format': 'mah_vla_training_v1', 'step': step})
        metrics.log_checkpoint(str(directory), step=step)

    metrics.update(
        status='training',
        total_steps=config['max_steps'],
        current_step=step,
        trainable_params=sum(p.numel() for p in parameters),
    )
    from backend.services.trainers.profile import TrainingProfile
    profile = TrainingProfile(device)
    if env is not None:
        from backend.services import vla_online
        if step >= config['online_after'] or (not step and config.get('compare_initial')):
            vla_online.evaluate(env,model,config,stats,device,step,metrics)
    while step < config['max_steps']:
        profile.phase('prepare')
        step_lr=optimizer.param_groups[0]['lr']
        model.train()
        if observer:
            observer.begin(step + 1)
        optimizer.zero_grad(set_to_none=True)
        online = env is not None and step >= config['online_after']
        if online:
            profile.phase('gradients')
            total_loss = vla_online.update(env,model,config,stats,device,step,metrics)
        else:
            # Only stage row references. Decode images one microbatch at a time.
            microbatches = []
            for _ in range(config['gradient_accumulation']):
                rows = []
                for _ in range(config['batch_size']):
                    if cursor >= len(order):
                        order = torch.randperm(len(data), generator=generator).tolist()
                        cursor = 0
                    rows.append(data.rows[order[cursor]])
                    cursor += 1
                microbatches.append(rows)
            weights = update_weights(microbatches, external)
            total_loss = 0.0
            components = 0.0
            for rows, weight in zip(microbatches, weights, strict=True):
                profile.phase('prepare')
                inputs, states, targets, mask = prepare(rows)
                profile.phase('gradients')
                with amp():
                    if offline is not None:
                        loss, parts = offline.loss(model, inputs, states, targets, rows, prepare)
                        components = components + torch.stack(parts).detach() * weight
                    elif external:
                        loss, _ = model.loss(inputs)
                    else:
                        predictions = model(inputs, states)
                        loss = action_loss(predictions, targets, mask, config)
                    weighted_loss = loss * weight
                    if config.get('architecture') == 'blueprint_vla':
                        from homellm.models.blocks.recurrent import auxiliary_losses

                        aux = auxiliary_losses(model.research_core.graph)
                        if aux:
                            weighted_loss = weighted_loss + 0.01 * torch.stack(aux).sum() / len(microbatches)
                if not torch.isfinite(weighted_loss):
                    raise ValueError('Action loss is not finite')
                scaler.scale(weighted_loss).backward()
                total_loss += weighted_loss.detach()
        profile.phase('optimizer')
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        if not torch.isfinite(norm):
            raise ValueError('Action gradients are not finite')
        if observer:
            signals = observer.collect()
            if signals:
                metrics.update(research_signals=signals)
        if online and norm.item() == 0:
            # Tied groups must not move via residual Adam moments or weight decay.
            optimizer.zero_grad(set_to_none=True)
        scaler.step(optimizer)
        if offline is not None:
            offline.sync()
            critic, actor, diagnostic = components.tolist()
            metrics.update(critic_loss=critic, actor_loss=actor, offline_diagnostic=diagnostic)
        scaler.update()
        scheduler.step()
        step += 1
        metrics.metrics['training_profile'] = profile.finish(0)
        total_loss = float(total_loss)
        metrics.log_step(step, total_loss, step_lr)
        metrics.metrics.setdefault('grad_norm_history', []).append(float(norm))
        metrics.update(action_loss=total_loss, optimizer_step=step, action_phase='grpo' if online else config.get('offline_method','bc'))
        if env is not None and (step==config['online_after'] or
                online and (step%config['eval_every']==0 or step==config['max_steps'])):
            vla_online.evaluate(env,model,config,stats,device,step,metrics)
        if validation and (step % config['eval_every'] == 0 or step == config['max_steps']):
            model.eval()
            losses, valid_count, total_error, class_correct = 0.0, 0.0, 0.0, 0.0
            with torch.no_grad():
                for offset in range(0, len(validation), config['batch_size']):
                    inputs, states, targets, mask = prepare(
                        validation.rows[offset : offset + config['batch_size']]
                    )
                    with amp():
                        if external:
                            loss, _ = model.loss(inputs)
                            predictions = model.predict(inputs)
                        else:
                            predictions = model(inputs, states)
                            loss = action_loss(predictions, targets, mask, config)
                    count = float(mask.sum())
                    losses += float(loss) * count
                    valid_count += count
                    if config['action_type'] != 'discrete':
                        if external:
                            from backend.services.vla_policy_runtime import denormalize

                            error = (
                                denormalize(model, predictions.float(), stats)
                                - denormalize(model, targets, stats)
                            ).abs()
                        else:
                            error = (
                                predictions[..., : config['action_dim']].float()
                                - targets[..., : config['action_dim']]
                            ).abs() * predictions.new_tensor(stats['action']['std'])
                        total_error += float((error.mean(-1) * mask).sum())
                    else:
                        total_error += float(((predictions.argmax(-1) == targets) * mask).sum())
                    if config['action_type'] == 'hybrid':
                        offset = config['action_dim']
                        for index, classes in enumerate(config['discrete_classes']):
                            class_correct += float(
                                (
                                    (
                                        predictions[..., offset : offset + classes].argmax(-1)
                                        == targets[..., config['action_dim'] + index].long()
                                    )
                                    * mask
                                ).sum()
                            )
                            offset += classes
            if config['action_type'] == 'hybrid':
                metrics.metrics['action_accuracy'] = class_correct / (
                    valid_count * len(config['discrete_classes'])
                )
            metrics.metrics.setdefault('val_steps_history', []).append(step)
            metrics.metrics.setdefault('val_loss_history', []).append(losses / valid_count)
            metrics.update(
                current_val_loss=losses / valid_count,
                **(
                    {'action_mae': total_error / valid_count}
                    if config['action_type'] != 'discrete'
                    else {'action_accuracy': total_error / valid_count}
                ),
            )
        if step % config['save_every'] == 0:
            checkpoint(Path(config['output_dir']) / f'checkpoint-{step}')
    final = Path(config['output_dir']) / 'final_model'
    checkpoint(final, final=True)
    if observer:
        observer.close()
    metrics.update(status='completed', final_model_dir=str(final))
