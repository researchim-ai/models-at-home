"""Plan bounded training and architecture sweeps without loading a model or starting workers."""
from copy import deepcopy
from itertools import product
from pathlib import Path
import math
import random
import re
import statistics
import uuid

from backend.paths import safe_id
from backend.services.posttraining import objective
from . import queue
from .inventory import read, public


def data_snapshot(config):
    """Cheap change guard for shared files. Does not read images or hash large datasets."""
    result = {}
    for key in ('data_path', 'val_data_path'):
        path = Path(config[key])
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f'{key} must point to a nonempty file')
        info = path.stat()
        result[key] = dict(path=str(path), size=info.st_size, updated_ns=info.st_mtime_ns)
    if Path(config['data_path']).samefile(config['val_data_path']):
        raise ValueError('Choose a separate validation file')
    return result


def architecture_grid(base, req, text_graph):
    """Freeze each graph before admitting any jobs. Never fall back to a mutable file."""
    if not req.architectures and not text_graph:
        return [(None, None)]
    expected = 'blueprint' if text_graph else 'blueprint_' + req.kind
    if not text_graph and (req.kind not in ('vlm', 'vla') or base.get('architecture') != expected):
        raise ValueError('Architecture comparisons require a Model Builder training configuration')
    if req.algorithms != [expected] or req.sample_size or req.compare_vision:
        raise ValueError('Use a full paired grid with one training method for architecture comparisons')
    if not base.get('val_data_path'):
        raise ValueError('Provide a separate validation dataset for the architecture series')
    if text_graph:
        if not (base.get('tokenizer_path') or base.get('model_id')):
            raise ValueError('Choose a shared tokenizer for all architectures')
        if base.get('base_model_path') or base.get('model_path') or base.get('training_backend') == 'unsloth':
            raise ValueError('Blueprint pretraining starts from scratch with the native engine')
    from backend.services.blueprints import validate, with_tokenizer
    from backend.services.blueprint_analysis import assert_analyzable, identity
    current = base.get('source_blueprint_spec') or base.get('model_blueprint_spec')
    if not current:
        raise ValueError('Open a saved architecture from Model Builder first')
    grid, seen = [], set()
    for name, spec in [('Current', current), *((a.name, a.blueprint) for a in req.architectures)]:
        spec = validate(spec)
        assert_analyzable(spec)
        if not text_graph and spec['max_position_embeddings'] != current.get('max_position_embeddings', 2048):
            raise ValueError('Use the same context length for multimodal variants')
        if text_graph and req.tasks and req.context_tokens > spec['max_position_embeddings']:
            raise ValueError('Benchmark context exceeds the architecture context')
        # Training settings come from the shared launch page, not recipe metadata.
        contract = {k:v for k,v in spec.items() if k != 'training'}
        if not text_graph:
            from backend.services.blueprint_multimodal import BYTE_VOCAB
            contract = with_tokenizer(contract, BYTE_VOCAB)
        digest = identity(contract)
        if digest in seen:
            raise ValueError('Duplicate architecture: ' + name)
        seen.add(digest)
        grid.append((f'{name[:32]} [{digest[:8]}]', spec))
    return grid


def plan(root, req):
    from backend.routes.training import _normalize_and_validate_training_config
    from backend.routes.vlm import _normalize_and_validate_vlm_config

    from backend.routes import vla, world_models

    text = req.kind == 'llm'
    normalize = _normalize_and_validate_training_config if text else _normalize_and_validate_vlm_config
    schema, _ = queue.adapter(req.kind)
    base = schema.model_validate(req.payload).model_dump()
    blueprint = req.kind == 'vlm' and base['architecture'] == 'blueprint_vlm'
    text_graph = text and base['stage'] == 'pretrain' and base['model_type'] == 'blueprint'
    graphs = architecture_grid(base, req, text_graph)
    policy = (text and not text_graph) or (req.kind == 'vlm' and not blueprint)
    compare = req.compare_vision
    if compare:
        if not base.get('vision_component') or policy:
            raise ValueError('Select a local JEPA image encoder before comparing transfer modes')
        if not base.get('val_data_path'):
            raise ValueError('Select a held-out dataset for the encoder comparison')
        if req.sample_size:
            raise ValueError('Use the full grid for paired encoder comparisons')
    if base.get('policy_rollout_gpu') is not None:
        raise ValueError('Series use one device. Disable the separate rollout GPU.')
    control = req.kind == 'vla' and base['architecture'] == 'native_vla' and base['action_horizon'] == 1
    if control:
        from backend.services.vla_guides import OFFLINE
        supported = {'bc', *(key for key, (_, actions) in OFFLINE.items() if base['action_type'] in actions)}
        if req.algorithms != ['native_vla'] and not set(req.algorithms).issubset(supported):
            raise ValueError('Choose methods compatible with the selected action type')
    elif not policy and not text_graph and req.algorithms != [base['architecture']]:
        raise ValueError('Keep the selected architecture fixed for this series')
    if base.get('resume_from_checkpoint') or base.get('resumed_from_run'):
        raise ValueError('Series require fresh runs')
    if policy and base['stage'] != ('grpo' if text else 'vlm_grpo'):
        raise ValueError('Select a new post-training run without resume')
    if req.resource == 'cpu':
        if (policy or text_graph) and (not text or base.get('mixed_precision') != 'no' or base.get('tuning_method') == 'qlora'):
            raise ValueError('CPU series require LLM with mixed precision disabled and no QLoRA')
        base['gpu_ids'] = []
    if req.tasks:
        if not text:
            raise ValueError('The benchmark harness accepts text models only')
        if req.snapshot == 'best' and (text_graph or not base.get('policy_save_best')):
            raise ValueError('Enable best checkpoint saving and configure held-out validation first')
    axes = (req.algorithms, req.learning_rates, req.seeds)
    if any(len(set(axis)) != len(axis) for axis in axes):
        raise ValueError('Remove duplicate axis values')
    variants = list(product(*axes))
    if req.sample_size:
        if req.sample_size > len(variants):
            raise ValueError('Sample exceeds the grid size')
        variants = random.Random(req.search_seed).sample(variants, req.sample_size)
    modes = ('scratch', 'frozen', 'finetune') if compare else (None,)
    if len(variants) * len(modes) * len(graphs) > 32:
        raise ValueError('Select at most 32 training runs or use a random subset')

    identifier = uuid.uuid4().hex
    rows, preview = [], []
    shared_files = None
    for (algorithm, lr, seed), mode, (title, spec) in product(variants, modes, graphs):
        if control and algorithm == 'native_vla':
            algorithm = base['offline_method']
        if policy and objective(algorithm).mode != objective(base['grpo_algorithm']).mode:
            raise ValueError('All algorithms must use the same training mode and data format')
        variant_name = title or (f'{algorithm} / {mode}' if mode else algorithm)
        label = f'{req.name[:45]} · {variant_name} · {lr:g} · {seed}'
        payload = dict(base, experiment_name=label, output_dir='out', seed=seed, learning_rate=lr)
        if spec is not None:
            payload.update(model_blueprint='', model_blueprint_spec=deepcopy(spec))
            if text_graph:
                payload.update(hidden_size=spec['hidden_size'], vocab_size=spec['vocab_size'])
            else:
                payload.update(source_blueprint_spec=deepcopy(spec), model_path='')
        if mode:
            payload['vision_component'] = None if mode == 'scratch' else dict(base['vision_component'], frozen=mode == 'frozen')
        if control:
            payload['offline_method'] = algorithm
        if text and policy:
            payload['grpo_learning_rate'] = lr
        if policy and algorithm != base['grpo_algorithm']:
            method = objective(algorithm)
            payload.update(policy_params={}, grpo_clip_eps_low=method.clip_low,
                           grpo_clip_eps_high=method.clip_high, grpo_kl_weight=method.text_kl)
            for key in ('preference_beta', 'preference_margin'):
                payload.pop(key, None)
        if policy:
            payload['grpo_algorithm'] = algorithm
        args = (req.priority, req.memory_gib, req.resource)
        row = queue.prepare(req.kind, payload, label, *args)
        cfg = deepcopy(row['payload'])
        if policy or blueprint or text_graph:
            normalize(cfg)
        else:
            module = vla if req.kind == 'vla' else world_models
            cfg = module.normalized(schema.model_validate(cfg))
        if text and policy and not cfg['llm_grpo_worker_version']:
            raise ValueError('Choose the single-device native engine with standard precision')
        variant = dict(algorithm=variant_name, learning_rate=lr, seed=seed)
        if spec is not None:
            files = data_snapshot(cfg)
            if shared_files is not None and shared_files != files:
                raise ValueError('Dataset changed during series planning')
            shared_files = files
            # Dispatch the same resolved paths even if a dataset symlink is retargeted.
            row['payload'].update(dataset_path=cfg['data_path'], val_data_path=cfg['val_data_path'])
            if 'data_path' in row['payload']:
                row['payload']['data_path'] = cfg['data_path']
            if text_graph:
                row['payload']['liger_fused_ce'] = False
            row['series_files'] = files
            variant['baseline'] = title == graphs[0][0]
            variant['blocks'] = len(spec['blocks'])
            variant['hidden_size'] = spec['hidden_size']
        row.update(series_id=identifier, variant=variant)
        rows.append(row)
        preview.append(dict(**variant, kl=cfg.get('grpo_kl_weight') if policy else None, clip_low=cfg.get('grpo_clip_eps_low'),
                            clip_high=cfg.get('grpo_clip_eps_high')))
        if req.tasks:
            if cfg['tuning_method'] == 'qlora' or (cfg.get('use_lora') and not cfg.get('merge_lora')):
                raise ValueError('Benchmarking requires full weights or merged LoRA')
            benchmark = dict(name=label[:100], model_path='<pending>', tasks=req.tasks,
                             limit=req.limit, context_tokens=req.context_tokens, max_new_tokens=req.max_new_tokens)
            child = queue.prepare('benchmarking', benchmark, label + ' · ' + req.snapshot, *args)
            child.update(series_id=identifier, variant=variant, depends_on=row['id'],
                         snapshot=req.snapshot, gpu_id=(cfg.get('gpu_ids') or [0])[0],
                         reason='Waiting for training to complete')
            rows.append(child)
    if not req.preview:
        queue.enqueue_many(root, rows)
    return dict(series_id=None if req.preview else identifier, variants=preview, jobs=len(rows))


def resolve_snapshot(root, row, parent):
    if not parent or parent['status'] in {'error', 'stopped', 'interrupted'}:
        raise ValueError('Training did not complete. Retry training before retrying this dependent task.')
    if parent['status'] != 'completed':
        return False
    run = safe_id(root / '.runs', parent['run_id'])
    folder = (root / 'out' / parent['run_id']).resolve()
    if Path(read(run / 'config.json').get('output_dir', '')).resolve() != folder:
        raise ValueError('Unexpected training output directory')
    target = folder / 'final_model'
    if row['snapshot'] == 'best':
        stats = read(run / 'metrics.json').get('policy_stats') or {}
        target = Path(stats.get('best_path') or '')
        if not re.fullmatch(r'best-step-\d+', target.name):
            raise ValueError('Training did not save a best checkpoint')
    if not target.is_dir() or target.resolve().parent != folder:
        raise ValueError('Selected training snapshot is unavailable')
    if row.get('agent_pipeline'):
        if not (target / 'config.json').is_file() or not any(
            p.stat().st_size for p in target.glob('*.safetensors') if p.name != 'adapter_model.safetensors'
        ):
            raise ValueError('The preceding stage did not export complete merged weights')
        if row['kind'] == 'llm':
            row['payload']['base_model_path'] = str(target.resolve())
            row['payload']['tokenizer_path'] = str(target.resolve())
    row['payload']['model_path'] = str(target.resolve())
    return True


def report(root, identifier):
    rows, groups, architectures = [], {}, {}
    shared_files = None
    state = queue.state(root)
    for entry in state['entries']:
        if entry.get('series_id') != identifier:
            continue
        variant = entry['variant']
        if entry.get('series_files'):
            shared_files = entry['series_files']
            architectures[variant['algorithm']] = entry['payload']['model_blueprint_spec']
        run_id = entry.get('run_id')
        row = dict(**variant, kind=entry['kind'], run_id=run_id, status=entry['status'],
                   reason=entry['reason'], scores=[])
        rows.append(row)
        if not run_id:
            continue
        run = safe_id(root / '.runs', run_id)
        if entry['kind'] == 'benchmarking':
            result = read(run / 'artifacts' / 'result.json')
            row['scores'] = result.get('rows', [])
            row['limit'] = entry['payload']['limit']
            if result.get('status') != 'completed' or result.get('failed_tasks'):
                row['partial'] = True
                continue
        elif (entry['kind'] in ('vla', 'world') or entry['payload'].get('architecture') == 'blueprint_vlm'
              or entry['payload'].get('model_type') == 'blueprint'):
            metrics = read(run / 'metrics.json')
            if metrics.get('current_val_loss') is not None:
                row['scores'] = [dict(benchmark='holdout', task='last', metric='loss', value=metrics['current_val_loss'])]
                row['step'] = (metrics.get('val_steps_history') or [None])[-1]
            if entry['kind'] == 'vla' and row.get('step'):
                for metric in ('action_mae', 'action_accuracy'):
                    if metrics.get(metric) is not None:
                        row['scores'].append(dict(benchmark='holdout', task='last', metric=metric, value=metrics[metric]))
            profile = metrics.get('training_profile') or {}
            phases = profile.get('mean', {}).get('phases_ms', {})
            if phases:
                row['scores'].append(dict(benchmark='performance', task='mean', metric='step_ms', value=sum(phases.values())))
            if profile.get('peak_allocated_mib') is not None:
                row['scores'].append(dict(benchmark='performance', task='peak', metric='VRAM_MiB', value=profile['peak_allocated_mib']))
        else:
            stats = read(run / 'metrics.json').get('policy_stats') or {}
            history = stats.get('history') or []
            if history:
                row['scores'] = [dict(benchmark='holdout', task='last', metric='reward', value=history[-1]['reward'])]
                row['step'] = history[-1]['step']
                row['scores'].extend(dict(benchmark='holdout/task', task=t['name'], metric='reward', value=t['reward'])
                                     for t in history[-1].get('tasks', []))
        if entry['status'] == 'completed':
            for score in row['scores']:
                if isinstance(score.get('value'), (int, float)) and math.isfinite(score['value']):
                    key = (variant['algorithm'], variant['learning_rate'], score['benchmark'], score['task'], score['metric'])
                    groups.setdefault(key, []).append(score['value'])
    # Never pair partial runs or compare different seeds, budgets or evaluation steps.
    reference = {}
    for row in rows:
        if not row.get('blocks') or row['status'] != 'completed' or not row.get('step'):
            continue
        loss = next((s['value'] for s in row['scores'] if s['benchmark']=='holdout' and s['metric']=='loss'), None)
        if not isinstance(loss, (float, int)) or not math.isfinite(loss):
            continue
        key = (row['kind'], row['learning_rate'], row['seed'], row['step'])
        if row.get('baseline'):
            reference[key] = loss
        elif key in reference:
            row['loss_delta'] = loss - reference[key]
    return public(dict(rows=rows, queue_enabled=state['enabled'], architectures=architectures,
                       files=shared_files, summary=[
        dict(algorithm=a, learning_rate=lr, benchmark=b, task=t, metric=m, count=len(values),
             mean=statistics.mean(values), sd=statistics.stdev(values) if len(values)>1 else None)
        for (a, lr, b, t, m), values in groups.items()
    ]))
