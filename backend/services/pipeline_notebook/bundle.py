"""Bundle only trusted sources, without loading ML modules."""
from pathlib import Path

from backend.services.rewards.registry import EXTENSIONS
from backend.services.pipelines.stages import stage_for
from backend.services.models.registry import ARCHITECTURES
from backend.paths import bundled_runtime_root
from backend.services.posttraining import objective, objective_module, source_modules

ROOT = Path(__file__).resolve().parents[3]
# Never enumerate the user's workspace, downloaded models, notebooks or Python paths.
COMMON = """
backend.__init__ backend.paths backend.routes.__init__ backend.services.__init__ backend.services.lesson backend.services.peft_methods backend.services.optimizer_methods
backend.services.processes backend.services.metrics backend.services.runtime_environment
backend.services.launch_provenance backend.services.native_checkpoints backend.services.research_signals
backend.services.vlm_runtime backend.services.custom_models backend.services.blueprints
backend.services.vision_components backend.services.jepa.__init__ backend.services.jepa.catalog
backend.services.blueprint_multimodal backend.services.pipelines.__init__ backend.services.pipelines.stages
backend.services.accelerators.__init__ backend.services.accelerators.attention backend.services.accelerators.runtime
backend.services.models.__init__ backend.services.models.registry
backend.services.blueprint_catalog backend.services.blueprint_analysis backend.services.blueprint_knowledge
homellm.__init__ homellm.app.__init__ homellm.models.__init__ homellm.models.adapters
homellm.models.blueprint homellm.models.blueprint_model homellm.models.blocks.__init__
homellm.models.blocks.recurrent homellm.models.device_safe_liger homellm.models.builder
homellm.models.memory_estimator homellm.training.__init__ homellm.training.pretrain
homellm.training.sft homellm.training.optimizers homellm.training.vlm_common homellm.training.vlm_data
homellm.training.vlm_pretrain homellm.training.vlm_sft homellm.training.vlm_grpo
homellm.training.rl.__init__ homellm.training.rl.config.__init__ homellm.training.rl.config.base
homellm.training.rl.config.grpo homellm.training.rl.config.drgrpo homellm.training.rl.config.sdpo
homellm.training.rl.config.dapo homellm.training.rl.data.__init__ homellm.training.rl.data.base
homellm.training.rl.data.gsm8k homellm.training.rl.experience homellm.training.rl.legacy_config
homellm.training.rl.liger_utils homellm.training.rl.loss homellm.training.rl.rewards.__init__
homellm.training.rl.rewards.base homellm.training.rl.rewards.format homellm.training.rl.rewards.math
homellm.training.rl.rollout homellm.training.rl.rollout_engine homellm.training.rl.trainer
""".split()


def selected_modules(kind, cfg):
    if kind == 'world':
        return ['backend.services.' + name for name in ('world_data', 'world_model', 'world_training', 'world_worker')]
    stage = cfg['stage']
    spec = stage_for(kind, stage)
    worker = 'backend.services.' + spec.worker
    modules = ['backend.services.peft_methods'] if cfg.get('peft_variant') else []
    if cfg.get('optimizer') in ('galore', 'adafactor'):
        modules.append('homellm.training.factored')
    elif cfg.get('optimizer') == 'muon':
        modules.append('homellm.training.optimizers')
    if cfg.get('model_type') == 'blueprint' or cfg.get('architecture', '').startswith('blueprint'):
        modules += ['backend.services.blueprint_model', 'homellm.models.blocks.recurrent']
    if kind == 'vla':
        modules += ['backend.services.vla_data', 'backend.services.vla_model']
        if cfg.get('online_env'):
            modules += ['backend.services.vla_online','backend.services.environments.__init__',
                        *['backend.services.environments.simulation.'+name for name in
                          ('__init__','contract','grid','gymnasium','fetch')]]
        if cfg.get('offline_method', 'bc') != 'bc':
            modules.append('backend.services.vla_offline')
        if cfg['architecture'] in ('act', 'smolvla', 'pi0'):
            modules += ['backend.services.vla_lerobot']
        elif cfg['architecture'] == 'openvla':
            modules += ['backend.services.vla_openvla']
        return modules + [spec.implementation, worker]
    if stage in ('grpo', 'vlm_grpo'):
        modules += ['homellm.training.rl.rewards.base', 'homellm.training.rl.loss']
        if cfg.get('llm_grpo_worker_version') == 0:
            modules += ['homellm.training.rl.trainer', 'homellm.training.rl.train_rl']
        else:
            modules.append('backend.services.rewards.blend')
            if cfg.get('grpo_reward_recipe'):
                modules.append('backend.services.rewards.recipe')
                if cfg['grpo_reward_recipe'].get('neural'):
                    modules.append('backend.services.rewards.neural')
                ids = [t['id'] for t in cfg['grpo_reward_recipe']['terms']]
                modules.extend(EXTENSIONS[key].__name__ for key in ids if key in EXTENSIONS)
                if set(ids) & {'semantic', 'judge', 'python_io'}:
                    modules.append('backend.services.rewards.external')
                if 'python_io' in ids:
                    modules += ['backend.services.benchmarking.__init__', 'backend.services.benchmarking.code_sandbox']
            for key in (cfg.get('grpo_reward_fn'), (cfg.get('grpo_secondary_reward') or {}).get('id')):
                if key in EXTENSIONS:
                    modules.append(EXTENSIONS[key].__name__)
            if objective(cfg['grpo_algorithm']).mode != 'rollout':
                modules.append('backend.services.posttraining.preferences')
                if cfg['grpo_algorithm'] == 'online_dpo':
                    modules.append('backend.services.posttraining.algorithms.dpo')
            modules += [objective_module(cfg['grpo_algorithm']), 'backend.services.trainers.policy',
                        'backend.services.trainers.evaluation', 'backend.services.trainers.preference', 'backend.services.trainers.profile', 'backend.services.trainers.inspector', 'backend.services.trainers.update']
            modules += ['backend.services.trainers.curriculum', 'backend.services.environments.online',
                        'backend.services.trainers.interaction']
            if kind == 'llm':
                if cfg.get('policy_rollout_gpu') is not None:
                    modules.append({
                        'vllm':'homellm.training.rl.vllm_worker',
                        'sglang':'homellm.training.rl.sglang_worker',
                        'transformers':'homellm.training.rl.transformers_worker',
                    }[cfg.get('policy_rollout_engine','vllm')])
                modules += ['backend.services.trainers.transfer', 'backend.services.trainers.rounds', 'backend.services.trainers.prefetch', 'backend.services.datasets.text', 'backend.services.rewards.text', spec.implementation]
            else:
                modules += ['backend.services.trainers.frames', 'backend.services.datasets.vision', 'backend.services.rewards.vision',
                            spec.implementation, 'backend.services.vlm_native_trainer']
        return modules + [worker]
    if kind == 'vlm':
        modules += ['homellm.training.vlm_data', 'backend.services.vlm_runtime']
        modules += ['backend.services.blueprint_vlm' if cfg['architecture'] == 'blueprint_vlm'
                    else spec.implementation]
        return modules + [worker]
    modules += [spec.implementation, 'backend.services.models.text_adapter']
    modules += ['homellm.training.unsloth_sft' if cfg['training_backend'] == 'unsloth'
                else 'homellm.app.trainer_worker']
    return modules + [worker]


def sources(kind, cfg):
    runtime = bundled_runtime_root()
    if not runtime:
        raise ValueError('Studio training runtime missing')
    modules = COMMON + [model.module for model in ARCHITECTURES]
    if kind == 'world':
        modules = ['backend.__init__', 'backend.paths', 'backend.routes.__init__','backend.routes.world_models',
                   'backend.services.__init__', 'backend.services.launch_provenance', 'backend.services.processes','backend.services.world_resources',
                   'backend.services.vlm_environment','backend.services.runtime_environment',
                   'backend.services.jepa.__init__','backend.services.jepa.catalog','backend.services.vision_components']
    if kind in ('llm', 'vlm'):
        modules += ['backend.routes.policy', *source_modules(), 'backend.services.rewards.__init__',
                    'backend.services.rewards.registry', 'backend.services.rewards.blend',
                    'backend.services.rewards.neural', 'backend.services.rewards.recipe', *(module.__name__ for module in EXTENSIONS.values())]
        if cfg['stage'] in ('grpo', 'vlm_grpo') and cfg.get('llm_grpo_worker_version') != 0:
            modules += ['backend.services.trainers.__init__', 'backend.services.datasets.__init__']
    if kind == 'llm':
        modules += ['backend.routes.training', 'backend.services.text_environment',
                    'backend.services.sft', 'homellm.app.trainer_worker', 'homellm.training.unsloth_sft']
    elif kind != 'world':
        modules += ['backend.routes.' + kind, 'backend.services.vlm_environment',
                    'backend.services.vlm_runtime', 'backend.services.vlm_recipes']
        if kind == 'vlm':
            modules += ['backend.services.vlm_preflight', 'backend.services.vlm_preflight_worker',
                        'backend.services.blueprint_vlm', 'backend.services.vla_data']
        else:
            modules += ['backend.services.vla_policy_runtime', 'backend.services.vla_policies']
            if cfg['architecture'] == 'openvla':
                modules += ['backend.vendor.__init__', 'backend.vendor.openvla.__init__',
                            'backend.vendor.openvla.configuration_prismatic',
                            'backend.vendor.openvla.modeling_prismatic',
                            'backend.vendor.openvla.processing_prismatic']
    if kind in ('world','vla') or cfg.get('architecture') == 'blueprint_vlm':
        modules += ['backend.services.trainers.__init__', 'backend.services.trainers.profile']
    if cfg.get('vision_component'):
        modules += ['backend.services.jepa.model', 'backend.services.vision_adapter']
    selected = selected_modules(kind, cfg)
    files = {}

    def add(base, rel, dest):
        path = base / rel
        if not path.resolve().is_relative_to(base.resolve()) or path.is_symlink():
            raise ValueError('Unexpected source location')
        files[dest] = path.read_text(encoding='utf-8')

    def filename(module):
        rel = module.replace('.', '/') + '.py'
        return 'models-at-home/' + rel if module.startswith('homellm.') else rel

    for module in dict.fromkeys(modules + selected):
        base = runtime if module.startswith('homellm.') else ROOT
        add(base, module.replace('.', '/') + '.py', filename(module))
    if (runtime / 'LICENSE').is_file():
        add(runtime, 'LICENSE', 'models-at-home/LICENSE')
    if cfg.get('architecture') == 'openvla':
        for name in ('LICENSE', 'UPSTREAM.txt'):
            rel = 'backend/vendor/openvla/' + name
            add(ROOT, rel, rel)
    if kind == 'llm' and cfg['parallel_mode'] != 'single':
        from backend.routes.training import _resolve_accel_config
        path = _resolve_accel_config(cfg['parallel_mode'])
        if not path:
            raise ValueError('Missing Accelerate configuration')
        rel = 'configs/' + Path(path).name
        add(runtime, rel, 'models-at-home/' + rel)
    if cfg.get('vision_component'):
        import base64
        import json
        from backend.services.vision_components import verified
        meta, weights = verified(cfg)
        folder = 'models-at-home/.jepa/' + cfg['vision_component']['id'] + '/'
        files[folder + 'metrics.json'] = json.dumps(dict(status='completed'))
        files[folder + 'encoder.json'] = json.dumps(meta)
        files[folder + 'encoder.safetensors.b64'] = base64.b64encode(weights).decode('ascii')
    return files, [filename(m) for m in selected]
