"""Adapt a validated launch request to portable notebook settings."""
from pathlib import Path


def validate(kind, raw):
    if kind == 'world':
        from backend.routes.world_models import WorldRequest, normalized
        cfg = normalized(WorldRequest.model_validate(raw))
        return cfg, cfg.copy()
    from backend.routes import training, vlm, vla
    schema = {'llm': training.TrainingRequest, 'vlm': vlm.VLMTrainingRequest,
              'vla': vla.VLATrainingRequest}[kind]
    req = schema.model_validate(raw)
    cfg = req.model_dump()
    if kind == 'llm':
        training._normalize_and_validate_training_config(cfg)
    elif kind == 'vlm':
        vlm._normalize_and_validate_vlm_config(cfg)
    else:
        cfg = vla.normalized(req)
    # Round-trip the request, not worker-only derived fields. Collapse duplicate path aliases.
    params = req.model_dump()
    if kind == 'llm':
        from backend.routes.training import PROJECT_ROOT
        for key in ('model_path', 'base_model_path', 'tokenizer_path', 'model_id'):
            value = cfg.get(key)
            if value and not Path(value).is_absolute() and (PROJECT_ROOT / value).exists():
                cfg[key] = str((PROJECT_ROOT / value).resolve())
                params[key] = cfg[key]
    for key in ('model_blueprint_spec', 'source_blueprint_spec'):
        if cfg.get(key):
            params[key] = cfg[key]
    if cfg.get('peft_variant'):
        for field in ('merge_lora','liger_fused_ce','export_on_checkpoint'):
            if field in params:
                params[field] = cfg[field]
    if kind == 'llm' and cfg['stage'] == 'sft':
        params['sft_max_seq_length'] = cfg['seq_len']
    for key in ('dataset_path', 'val_data_path', 'data_base_dir', 'resume_from_checkpoint', 'model_path'):
        if cfg.get(key):
            params[key] = cfg[key]
    if cfg.get('stage') == 'grpo':
        params['dataset_path'] = cfg['data_path']
    for key in ('data_path', 'grpo_dataset_path'):
        params.pop(key, None)
    if cfg.get('base_model_path') and 'base_model_path' in params:
        params['model_path'] = cfg['base_model_path']
        params.pop('base_model_path')
    if kind == 'llm':
        for key in ('lora_rank', 'num_heads', 'epochs', 'flash_attention', 'gradient_checkpointing',
                    'liger_kernel', 'lr_schedule'):
            params.pop(key, None)
    if kind == 'vlm':
        params.pop('lora_rank', None)
    if kind == 'llm' and cfg['stage'] == 'grpo':
        params['max_steps'] = cfg['max_steps']
        params['learning_rate'] = cfg['learning_rate']
        for key in ('grpo_max_steps', 'grpo_max_optim_steps', 'grpo_learning_rate'):
            params.pop(key, None)
    return cfg, params
