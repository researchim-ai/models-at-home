"""Training endpoints: start/stop/list runs, continue training."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import time
import uuid
import sys
from collections import deque
import re
from typing import Literal
from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, HTTPException
from backend.services.pipelines.stages import stage_for
from backend.services.optimizer_methods import normalize as normalize_optimizer, comparison
from backend.services.peft_methods import run_summary
from backend.services.accelerators.runtime import configure_native_policy, validate_text_backend
from backend.services.posttraining import objective
from backend.services.rewards.registry import EXTENSIONS
from backend.services.rewards.recipe import Recipe
from backend.routes.policy import PolicySettings, validate_holdout, SecondaryReward, TextReward, ObjectiveId, apply_policy_defaults, validate_native_policy
from pydantic import BaseModel, ConfigDict, model_validator, Field
from backend.paths import get_project_root, safe_id, atomic_json
from backend.services import processes, metrics as run_metrics
from backend.services.text_environment import python_command as training_python

router = APIRouter()

PROJECT_ROOT = get_project_root(Path(__file__).parent.parent.parent / "models-at-home")
RUNS_DIR = PROJECT_ROOT / ".runs"
RUNS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR = PROJECT_ROOT / "out"


@router.get('/rollout-engines')
def rollout_engines():
    from backend.services.trainers.prefetch import rollout_engines as inspect_engines
    try:
        return inspect_engines()
    except ValueError as exc:
        raise HTTPException(400,str(exc)) from exc


class OnlinePart(BaseModel):
    model_config = ConfigDict(extra='forbid')
    scenario: str
    count: int = Field(ge=1, le=10000)
    validation: int = Field(ge=1, le=512)


class OnlineRequest(BaseModel):
    demonstrations: bool = False
    scenario: str | None = None
    mix: list[OnlinePart] | None = Field(default=None, min_length=2, max_length=32)
    seed: int = Field(default=42, ge=0, le=2**31-1)
    count: int = Field(default=128, ge=1, le=10000)
    validation: int = Field(default=8, ge=1, le=512)


class OnlinePlay(BaseModel):
    model_config = ConfigDict(extra='forbid')
    scenario: str = Field(max_length=48)
    seed: int = Field(default=42, ge=0, le=2**31-1)
    actions: list[str] = Field(default_factory=list, max_length=32)


@router.post('/online-environments/play')
def online_play(req: OnlinePlay):
    from backend.services.environments.online import play

    try:
        return play(req.scenario, req.seed, req.actions)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.get('/online-environments')
def online_catalog():
    from backend.services.environments.online import SCENARIOS
    return [dict(id=k, name=v.name, advanced=v.advanced, tools=v.tools, turns=v.turns, preview=v.task(42)['prompt'])
            for k,v in SCENARIOS.items()]


@router.post('/online-environments')
def online_prepare(req: OnlineRequest):
    from backend.services.environments.online import prepare, prepare_mix
    try:
        if req.mix is not None:
            if req.scenario is not None or req.model_fields_set.intersection({'count', 'validation'}):
                raise ValueError('Specify counts per scenario only when using a mix')
            result = prepare_mix(PROJECT_ROOT, [part.model_dump() for part in req.mix], req.seed)
        else:
            if not req.scenario:
                raise ValueError('Select a scenario or a mix')
            result = prepare(PROJECT_ROOT, req.scenario, req.seed, req.count, req.validation)
        if req.demonstrations:
            from backend.services.environments.demonstrations import export_train
            result['demonstrations'] = export_train(result['train'])
        return result
    except ValueError as exc:
        raise HTTPException(400,str(exc)) from exc


class TrainingRequest(PolicySettings):
    model_config = ConfigDict(allow_inf_nan=False)

    research_diagnostics: bool = False
    stage: Literal["pretrain", "continual_pretrain", "sft", "grpo"] = "pretrain"
    model_type: Literal['home', 'hf', 'home_moe', 'gpt2', 'blueprint'] = "home"
    model_blueprint: str = ''
    model_blueprint_spec: dict | None = None
    model_path: str = ""
    dataset_path: str = ""
    data_path: str = ""
    experiment_name: str = ""
    model_id: str = ""
    tokenizer_path: str = ""
    model_name_input: str = ""
    hidden_size: int = 512
    num_layers: int = 8
    n_heads: int = 8
    num_heads: int = 8
    intermediate_size: int = Field(default=0, ge=0)
    vocab_size: int = 50257
    dropout: float = Field(default=0.0, ge=0, lt=1)
    arch_preset: str = ""
    num_experts: int = 8
    num_experts_per_tok: int = 2
    expert_type: Literal['swiglu', 'mlp'] = "swiglu"
    optimizer: Literal['galore', 'adafactor', 'adamw', 'adamw_8bit', 'muon', 'magma_adamw'] = "adamw"
    batch_size: int = 4
    gradient_accumulation: int = 8
    learning_rate: float = 5e-4
    weight_decay: float = Field(default=0.1, ge=0)
    betas: str | tuple[float, float] = "0.9,0.95"
    resume_from_checkpoint: str = ""
    resumed_from_run: str = ""
    eps: float = Field(default=1e-8, gt=0)
    min_lr_ratio: float = Field(default=0.0, ge=0, le=1)
    training_mode: Literal["steps", "epochs"] = "steps"
    max_steps: int = 10000
    warmup_steps: int = 1000
    scheduler_resync_on_resume: bool = True
    lr_scheduler: str = "cosine"
    lr_schedule: str = ""
    mixed_precision: Literal['no', 'fp16', 'bf16'] = "bf16"
    fp16_pure: bool = False
    flash_attention: bool = True
    use_flash_attention: bool = True
    gradient_checkpointing: bool = True
    grad_checkpoint: bool = True
    liger_kernel: bool = True
    use_liger: bool = True
    liger_fused_ce: bool = True
    output_dir: str = "out"
    save_every: int = 100
    log_every: int = 10
    export_on_checkpoint: bool = True
    merge_lora: bool = True
    max_grad_norm: float = Field(default=1.0, ge=0)
    parallel_mode: Literal["single", "multi_gpu", "fsdp", "fsdp_offload", "deepspeed_zero2", "deepspeed_zero3", "deepspeed_zero3_offload"] = "single"
    gpu_ids: list[int] = []
    deepspeed_config: str = ""
    training_backend: Literal['models_at_home', 'models-at-home', 'unsloth'] = "models_at_home"
    # LoRA
    use_lora: bool = False
    tuning_method: Literal['full', 'lora', 'qlora'] = "full"
    lora_rank: int = 32
    lora_r: int = 32
    lora_alpha: int = Field(default=32, gt=0)
    lora_dropout: float = Field(default=0.05, ge=0, lt=1)
    lora_target_modules: list[str] = []
    # Pretrain / continual
    seq_len: int = 2048
    epochs: int = 1
    num_epochs: int = 1
    base_model_path: str = ""
    # SFT
    sft_chat_template: str = ""
    sft_data_format: Literal['chat', 'instruct'] = "chat"
    sft_max_seq_length: int = 2048
    sft_packing: bool = False
    sft_train_on_completions_only: bool = False
    # GRPO
    preference_beta: float | None = Field(default=None, gt=0, le=100)
    preference_margin: float | None = Field(default=None, ge=0, le=100)
    policy_deterministic: bool = False
    policy_rollout_engine: Literal['vllm','sglang','transformers'] = 'vllm'
    policy_rollout_mode: Literal['sync','corrected','async'] = 'sync'
    policy_rollout_cap: float = Field(default=2.,ge=1.,le=10.)
    policy_rollout_gpu: int | None = Field(default=None, ge=0)
    policy_fade_demos: bool = False
    policy_error_replay: bool = False
    policy_transfer_count: int = Field(default=0, ge=0, le=24, strict=True)
    policy_round_steps: int = Field(default=0, ge=0, le=1000000)
    policy_turns: int = Field(default=1, ge=1, le=32)
    grpo_algorithm: ObjectiveId = 'grpo'
    grpo_scoring_batch_size: int = Field(default=1, ge=1, le=4)
    grpo_group_size: int = 8
    grpo_temperature: float = 0.7
    grpo_max_new_tokens: int = 512
    grpo_kl_weight: float = 0.04
    grpo_clip_eps_high: float = 0.2
    grpo_clip_eps_low: float = 0.2
    grpo_prompt_batch_size: int = 8
    grpo_train_batch_size: int = 2
    grpo_max_prompts: int = 1000
    grpo_learning_rate: float = 0.0
    grpo_max_steps: int = 0
    grpo_max_optim_steps: int = 0
    grpo_reward_recipe: Recipe | None = None
    grpo_secondary_reward: SecondaryReward | None = None
    grpo_reward_fn: TextReward = "exact_match"
    grpo_reward_rules: list[dict] = []
    grpo_dataset_path: str = ""
    llm_grpo_worker_version: int = 1
    seed: int = Field(default=42, ge=0, le=2**32-1)
    grpo_max_refill_rounds: int = Field(default=3, ge=0, le=100)
    grpo_overlong_buffer: int = Field(default=0, ge=0)
    grpo_overlong_penalty: float = Field(default=-1.0, le=0)
    sdpo_success_threshold: float = Field(default=0.5, ge=0)
    sdpo_alpha: float = Field(default=0.5, ge=0, le=1)
    sdpo_loss_weight: float = Field(default=1.0, ge=0)
    sdpo_ema_rate: float = Field(default=0.0, ge=0, le=1)
    sdpo_full_logit_distillation: bool = False
    sdpo_distillation_topk: int | None = Field(default=None, gt=0)



    @model_validator(mode="before")
    @classmethod
    def normalize_aliases(cls, values):
        values = dict(values)
        apply_policy_defaults(values)
        if values.get('model_type') == 'checkpoint' and values.get('stage') in ('sft', 'continual_pretrain', 'grpo'):
            values['model_type'] = 'hf'
        for canonical, alias in (("n_heads", "num_heads"), ("lora_r", "lora_rank"),
                                 ("use_flash_attention", "flash_attention"),
                                 ("grad_checkpoint", "gradient_checkpointing"),
                                 ("use_liger", "liger_kernel"), ("num_epochs", "epochs"),
                                 ("lr_scheduler", "lr_schedule")):
            if canonical in values:
                values[alias] = values[canonical]
            elif alias in values:
                values[canonical] = values[alias]
        if values.get("stage") == "sft" and "sft_max_seq_length" in values:
            values["seq_len"] = values["sft_max_seq_length"]
        return values


@router.post("/start")
def start_training(req: TrainingRequest):
    return launch_training(req)


def launch_training(req: TrainingRequest, *, initial_adapter: str | None = None):
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
    run_dir = safe_id(RUNS_DIR, run_id)
    config = req.model_dump()
    try:
        _normalize_and_validate_training_config(config)
        worker_python = training_python(config)
    except ValueError as exc:
        raise HTTPException(400, str(exc))

    accel_config = None
    if req.parallel_mode != "single":
        if req.parallel_mode == 'multi_gpu' and req.gpu_ids and len(req.gpu_ids) < 2:
            raise HTTPException(400, 'Distributed training requires at least two selected GPUs')
        accel_config = _resolve_accel_config(req.parallel_mode)
        if not accel_config:
            raise HTTPException(400, f"Missing accelerate config for {req.parallel_mode}")
    if initial_adapter:
        if req.stage != 'grpo' or not config.get('llm_grpo_worker_version') or not config.get('use_lora'):
            raise ValueError('Adapter handoff requires native post-training')
        config['initial_adapter'] = initial_adapter
    config["run_id"] = run_id
    config["started_at"] = datetime.now().isoformat()
    config["ui_run_dir"] = str(run_dir)
    config["experiment_name"] = req.experiment_name.strip() or run_id
    base_output = Path(req.output_dir).expanduser()
    if not base_output.is_absolute():
        base_output = PROJECT_ROOT / base_output
    # Always allocate a fresh run directory, even when continuing an older run.
    config["output_dir"] = str((base_output / run_id).resolve())
    Path(config["output_dir"]).mkdir(parents=True, exist_ok=False)
    run_dir.mkdir(parents=True, exist_ok=False)
    atomic_json(run_dir / "config.json", config)

    initial_metrics = {
        "status": "initializing",
        "step": 0,
        "loss": 0,
        "learning_rate": config["learning_rate"],
    }
    atomic_json(run_dir / "metrics.json", initial_metrics)

    env = os.environ.copy()
    env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

    cmd = stage_for('llm', req.stage).command(worker_python, run_dir)

    if accel_config:
        launch = [worker_python, '-m', 'accelerate.commands.launch', '--config_file', accel_config,
                  '--mixed_precision', 'no' if req.fp16_pure and req.mixed_precision == 'fp16' else req.mixed_precision]
        if req.gpu_ids:
            launch += ['--num_processes', str(len(req.gpu_ids))]
        cmd = launch + cmd[1:]

    if req.gpu_ids:
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in req.gpu_ids)

    proc = processes.launch(run_dir, cmd, cwd=PROJECT_ROOT, env=env)
    _raise_if_exited_early(proc, run_dir)

    active_run = {"run_id": run_id, "started_at": datetime.now().isoformat(), "config": config}
    atomic_json(RUNS_DIR / "active_run.json", active_run)

    return {"run_id": run_id}


@router.post("/stop/{run_id}")
def stop_training(run_id: str):
    run_dir = safe_id(RUNS_DIR, run_id)
    if not (run_dir / "config.json").is_file():
        raise HTTPException(404, "Run not found")
    processes.stop(run_dir)
    active_path = RUNS_DIR / "active_run.json"
    if active_path.exists():
        try:
            if json.loads(active_path.read_text()).get("run_id") == run_id:
                active_path.unlink(missing_ok=True)
        except (ValueError, OSError):
            pass

    return {"success": True}


@router.get("/runs")
def list_runs():
    runs = []
    if not RUNS_DIR.exists():
        return {"runs": []}

    for d in sorted(RUNS_DIR.iterdir(), reverse=True):
        if not d.is_dir() or not (d / "config.json").is_file():
            continue

        config_file = d / "config.json"
        metrics_file = d / "metrics.json"

        config = {}
        if config_file.exists():
            try:
                config = json.loads(config_file.read_text())
            except Exception:
                pass

        status = "unknown"
        metrics = {}
        current_step = 0
        total_steps = config.get("max_steps", 0)

        if metrics_file.exists():
            try:
                metrics = json.loads(metrics_file.read_text())
                status = metrics.get("status", "unknown")
                current_step = metrics.get("step", metrics.get("current_step", 0))
                total_steps = metrics.get("total_steps", total_steps)
            except Exception:
                pass

        checkpoints = []
        out_dir = _artifact_dir(config, d.name)
        if out_dir.exists():
            checkpoints = sorted([
                p.name for p in out_dir.iterdir()
                if p.is_dir() and p.name.startswith("checkpoint")
            ])

        runs.append({
            "optimizer_stats": comparison(config, metrics),
            "adapter": run_summary(config, metrics),
            "run_id": d.name,
            "process_running": processes.is_running(d),
            "stage": config.get("stage", "unknown"),
            "status": status,
            "started_at": config.get("started_at") or datetime.fromtimestamp(d.stat().st_mtime).isoformat(),
            "model_type": config.get("model_type", ""),
            "experiment_name": config.get("experiment_name", d.name),
            "config": config,
            "current_step": current_step,
            "total_steps": total_steps,
            "checkpoints": checkpoints,
            "final_model_path": str(out_dir / "final_model") if (out_dir / "final_model").is_dir() else None,
        })

    return {"runs": runs}


@router.get("/runs/{run_id}")
def get_run(run_id: str):
    run_dir = safe_id(RUNS_DIR, run_id)
    if not run_dir.exists():
        raise HTTPException(404, "Run not found")

    config = {}
    config_file = run_dir / "config.json"
    if config_file.exists():
        config = json.loads(config_file.read_text())

    metrics = {}
    metrics_file = run_dir / "metrics.json"
    if metrics_file.exists():
        try:
            metrics = json.loads(metrics_file.read_text())
        except Exception:
            pass

    return {
        "run_id": run_id,
        "process_running": processes.is_running(run_dir),
        "stage": config.get("stage", "unknown"),
        "status": metrics.get("status", "unknown"),
        "config": config,
        "current_step": metrics.get("step", metrics.get("current_step", 0)),
        "total_steps": metrics.get("total_steps", config.get("max_steps", 0)),
    }


@router.get("/runs/{run_id}/metrics")
def get_run_metrics(run_id: str, limit: int = 500):
    if not 1 <= limit <= 5000:
        raise HTTPException(400, "limit must be between 1 and 5000")
    run_dir = safe_id(RUNS_DIR, run_id)
    if not (run_dir / "config.json").is_file():
        raise HTTPException(404, "Run not found")
    data = run_metrics.read(run_dir / "metrics.json")
    return {"metrics": run_metrics.snapshot(data) if data is not None else None,
            "history": run_metrics.history(data, limit) if data is not None else []}


@router.delete("/runs/{run_id}")
def delete_run(run_id: str):
    import shutil
    run_dir = safe_id(RUNS_DIR, run_id)
    if processes.is_running(run_dir):
        raise HTTPException(409, "Stop the run before deleting it")
    if run_dir.exists():
        shutil.rmtree(run_dir)
    return {"success": True}


@router.get("/runs/{run_id}/logs")
def run_logs(run_id: str, lines: int = 500):
    """Return the last N lines of stdout/stderr logs for a run."""
    run_dir = safe_id(RUNS_DIR, run_id)
    if not 1 <= lines <= 10000:
        raise HTTPException(400, "lines must be between 1 and 10000")
    if not run_dir.exists():
        raise HTTPException(404, "Run not found")

    def _tail(path: Path, n: int) -> str:
        if not path.exists():
            return ""
        try:
            with path.open(errors="ignore") as log:
                return "".join(deque(log, maxlen=n)).rstrip("\n")
        except Exception:
            return ""

    return {
        "run_id": run_id,
        "stdout": _tail(run_dir / "stdout.log", lines),
        "stderr": _tail(run_dir / "stderr.log", lines),
    }


class ResumeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    max_steps: int | None = Field(default=None, gt=0)
    max_prompts: int | None = Field(default=None, gt=0)


@router.post("/runs/{run_id}/continue")
def continue_training(run_id: str, options: ResumeRequest | None = None):
    run_dir = safe_id(RUNS_DIR, run_id)
    config_file = run_dir / "config.json"
    if not config_file.exists():
        raise HTTPException(404, "Run config not found")

    if processes.is_running(run_dir):
        raise HTTPException(409, "Run is still running")
    config = json.loads(config_file.read_text())
    if config.get('peft_variant')=='adalora':
        raise HTTPException(400,'AdaLoRA requires a new run to rebuild rank statistics')
    if config.get('stage') == 'distillation':
        raise HTTPException(400, 'Distillation exports final weights only. Start a new run.')
    if config.get('stage') == 'sft' and config.get('training_backend') == 'unsloth':
        raise HTTPException(400, 'This Unsloth runtime does not support checkpoint resume')
    if config.get("stage") == "grpo" and config.get('llm_grpo_worker_version') != 1:
        raise HTTPException(400, "Legacy/TRL/distributed GRPO checkpoints cannot resume in the native text engine")
    if config.get('stage') == 'vlm_grpo' and config.get('vlm_worker_version') != 3:
        raise HTTPException(400, 'Legacy reward-filtered SFT or TRL checkpoints cannot resume as native VLM GRPO; start a new policy run')
    if config.get('stage') == 'vla_sft' and config.get('vla_worker_version') != 1:
        raise HTTPException(400, 'Unsupported VLA checkpoint version')
    if config.get('stage') == 'world_model' and config.get('world_worker_version') != 1:
        raise HTTPException(400, 'Unsupported world model checkpoint version')
    if config.get('stage') == 'world_foundation':
        raise HTTPException(400, 'Foundation generation/download jobs are not training checkpoints')
    artifact_dir = _artifact_dir(config, run_id)
    checkpoints = [p for p in artifact_dir.glob("checkpoint*") if p.is_dir()]
    if config.get('architecture') == 'blueprint_vlm':
        from backend.services.blueprint_vlm import complete_checkpoint
        checkpoints = [p for p in checkpoints if complete_checkpoint(p)]
    if config.get('stage') == 'vla_sft':
        from backend.routes.vla import complete_checkpoint
        checkpoints = [p for p in checkpoints if complete_checkpoint(p)]
    if config.get('stage') == 'world_model':
        from backend.routes.world_models import complete_checkpoint
        checkpoints = [p for p in checkpoints if complete_checkpoint(p)]
    if config.get('stage') == 'grpo':
        from backend.services.llm_native_trainer import complete_checkpoint
        checkpoints = [p for p in checkpoints if complete_checkpoint(p)]
    if config.get('stage') == 'vlm_grpo':
        checkpoints = [p for p in checkpoints if (p / 'native_manifest.json').is_file() and (p / 'native_state.pt').is_file()]
    if not checkpoints:
        raise HTTPException(400, "No checkpoint available to resume")
    def checkpoint_step(path):
        match = re.search(r"(?:step|-)(\d+)$", path.name)
        return (int(match.group(1)) if match else -1, path.stat().st_mtime)
    checkpoint = max(checkpoints, key=checkpoint_step)
    if options and options.max_prompts is not None:
        if config.get('stage') != 'grpo':
            raise HTTPException(400, 'max_prompts applies only to native LLM GRPO')
        config['grpo_max_prompts'] = options.max_prompts
    if config.get('stage') == 'grpo':
        manifest=json.loads((checkpoint/'native_manifest.json').read_text())
        if objective(config.get('grpo_algorithm', 'grpo')).mode in ('online', 'rollout') and manifest.get('cursor',0) >= config.get('grpo_max_prompts',1000) and not manifest.get('ngu_waiting') and manifest.get('pending_completions',0) == 0:
            raise HTTPException(400, 'GRPO generation budget is exhausted; increase max_prompts to continue training')
    if options and options.max_steps is not None:
        config["max_steps"] = options.max_steps
        if config.get('stage') == 'grpo':
            config['grpo_max_steps'] = config['grpo_max_optim_steps'] = options.max_steps
        config["training_mode"] = "steps"
    if config.get("training_mode", "steps") == "steps" and checkpoint_step(checkpoint)[0] >= config.get("max_steps", 0):
        raise HTTPException(400, "The checkpoint has reached max_steps; provide a larger max_steps to extend training")
    config["resume_from_checkpoint"] = str(checkpoint.resolve())
    config["resumed_from_run"] = run_id
    config["output_dir"] = str(artifact_dir.parent)
    if config.get('stage') == 'vla_sft':
        from backend.routes.vla import VLATrainingRequest, start
        return start(VLATrainingRequest(**config))
    if config.get('stage') == 'world_model':
        from backend.routes.world_models import WorldRequest, start
        return start(WorldRequest(**config))
    if str(config.get("stage", "")).startswith("vlm_"):
        from backend.routes.vlm import VLMTrainingRequest, start_vlm_training
        return start_vlm_training(VLMTrainingRequest(**config))
    req = TrainingRequest(**{k: v for k, v in config.items() if k in TrainingRequest.model_fields})
    return start_training(req)


@router.get("/runs/{run_id}/policy-steps")
def policy_step(run_id: str, step: int | None = None):
    """Only numeric, locally produced, size-bounded step snapshots are readable."""
    from backend.services.trainers.inspector import KEEP, snapshots
    run = safe_id(RUNS_DIR, run_id)
    if not run.is_dir():
        raise HTTPException(404, "Run not found")
    folder = run / "policy_steps"
    if folder.is_symlink():
        raise HTTPException(400, "Invalid policy directory")
    steps = snapshots(folder)[:KEEP]
    if step is None and steps:
        step = steps[0]
    if step not in steps:
        return {"steps": steps, "snapshot": None}
    path = folder / f"{step}.json"
    try:
        with path.open('rb') as handle:
            raw = handle.read(1_048_577)
        if len(raw) > 1_048_576:
            raise HTTPException(413, "Policy snapshot too large")
        data = json.loads(raw)
        if not isinstance(data, dict) or data.get('step') != step or data.get('schema') != 1:
            raise ValueError()
    except FileNotFoundError:
        return {"steps": steps, "snapshot": None}
    except (ValueError, OSError):
        raise HTTPException(422, "Invalid policy snapshot")
    return {"steps": steps, "snapshot": data}


@router.get("/runs/{run_id}/grpo-samples")
def grpo_samples(run_id: str, limit: int = 20):
    """Return recent GRPO sample generations from .runs/{id}/samples/ or samples.jsonl."""
    run_dir = safe_id(RUNS_DIR, run_id)
    if not run_dir.exists():
        raise HTTPException(404, "Run not found")

    if not 1 <= limit <= 1000:
        raise HTTPException(400, "limit must be between 1 and 1000")
    samples: list = []
    samples_file = run_dir / "samples.jsonl"
    if samples_file.exists():
        # Poll only the recent tail, even when a long run has collected GB of traces.
        with samples_file.open('rb') as stream:
            position = stream.seek(0, 2)
            chunks = []
            remaining = limit + 1
            while position and remaining > 0:
                size = min(position, 65536)
                position -= size
                stream.seek(position)
                block = stream.read(size)
                chunks.append(block)
                remaining -= block.count(b'\n')
        for line in b''.join(reversed(chunks)).splitlines()[-limit:]:
            try:
                samples.append(json.loads(line))
            except Exception:
                continue

    samples_dir = run_dir / "samples"
    if samples_dir.exists() and not samples:
        for f in sorted(samples_dir.glob("*.json"), reverse=True)[:limit]:
            try:
                samples.append(json.loads(f.read_text()))
            except Exception:
                continue

    return {"samples": samples}


def _artifact_dir(config: dict, run_id: str) -> Path:
    output = Path(config.get("output_dir") or "out").expanduser()
    if not output.is_absolute():
        output = PROJECT_ROOT / output
    # Legacy workers wrote directly into output_dir. Prefer actual artifacts there.
    if (output / "final_model").exists() or any(output.glob("checkpoint*")):
        return output
    legacy = output / (config.get("experiment_name") or run_id)
    return legacy if legacy.exists() else output


def _resolve_accel_config(mode: str) -> str | None:
    configs_dir = PROJECT_ROOT / "configs"
    mapping = {
        "multi_gpu": "accelerate_multi_gpu.yaml",
        "fsdp": "accelerate_fsdp.yaml",
        "fsdp_offload": "accelerate_fsdp_offload.yaml",
        "deepspeed_zero2": "accelerate_deepspeed_zero2.yaml",
        "deepspeed_zero3": "accelerate_deepspeed_zero3.yaml",
        "deepspeed_zero3_offload": "accelerate_deepspeed_zero3_offload.yaml",
    }
    filename = mapping.get(mode)
    if filename:
        path = configs_dir / filename
        if path.exists():
            return str(path)
    return None


def _resolve_existing_path(value: str, *, label: str) -> str:
    """Resolve a user-provided path against the models-at-home root."""
    if not value:
        raise ValueError(f"{label} is required")

    p = Path(value).expanduser()
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    p = p.resolve()

    if not p.exists():
        raise ValueError(f"{label} does not exist: {p}")
    return str(p)


def _normalize_and_validate_training_config(config: dict) -> None:
    """Make UI/API config compatible with the legacy training workers."""
    stage = config.get("stage", "pretrain")
    if config.get('grpo_algorithm') == 'drgrpo':
        config['grpo_algorithm'] = 'dr_grpo'
    if config.get('model_type') == 'blueprint' and stage == 'pretrain':
        from backend.services.blueprints import validate
        spec = config.get('model_blueprint_spec')
        if spec is None:
            path = _resolve_existing_path(config.get('model_blueprint', ''), label='blueprint')
            config['model_blueprint'] = path
            spec = json.loads(Path(path).read_text())
        spec = validate(spec)
        # Native graphs return their own loss, including any MoE auxiliary term.
        # The fused CE trainer expects hidden_states, which graph models do not expose.
        config['liger_fused_ce'] = False
        if config['seq_len'] > spec['max_position_embeddings']:
            raise ValueError('seq_len exceeds the blueprint context length')
        config['model_blueprint_spec'] = spec
        config['hidden_size'] = spec['hidden_size']
        config['vocab_size'] = spec['vocab_size']
    if config.get('policy_transfer_count'):
        from backend.services.trainers.transfer import validate_transfer
        validate_transfer(config)
    if config.get('policy_round_steps') or config.get('policy_fade_demos') or config.get('policy_error_replay'):
        from backend.services.trainers.rounds import validate_plan
        validate_plan(config)
    if config.get('policy_curriculum') and (
        stage != 'grpo' or config.get('parallel_mode', 'single') != 'single' or
        (config.get('fp16_pure') and config.get('mixed_precision') == 'fp16')
    ):
        raise ValueError('Adaptive task sampling requires native GRPO')
    if config.get('policy_deterministic') and (
        stage != 'grpo' or config.get('grpo_algorithm') != 'grpo'
        or config.get('training_backend') != 'models-at-home'
        or config.get('parallel_mode', 'single') != 'single' or config.get('fp16_pure')
        or (config.get('policy_rollout_gpu') is not None and config.get('policy_rollout_engine') != 'transformers')
    ):
        raise ValueError('Deterministic mode requires native LLM GRPO with local or Transformers generation')
    if config.get('policy_rollout_gpu') is not None:
        from backend.services.trainers.prefetch import validate_rollout
        validate_rollout(config)
    if len(set(config.get('gpu_ids', []))) != len(config.get('gpu_ids', [])):
        raise ValueError('gpu_ids must be unique')
    validate_text_backend(config)

    if stage == "pretrain" and config.get("model_type") == "hf":
        source = config.get("model_id") or config.get("base_model_path") or config.get("model_path")
        if not source:
            raise ValueError("HF pretrain requires a model ID or config directory")
        config["model_id"] = source
        config["tokenizer_path"] = config.get("tokenizer_path") or source
        # HFAdapter uses a non-empty base_model_path to load pretrained weights.
        config["base_model_path"] = ""
    elif stage == "pretrain":
        config["model_id"] = config.get("model_id") or "gpt2"
    if config.get("sft_chat_template"):
        config["chat_template"] = config["sft_chat_template"]
    if stage == 'sft':
        config['sft_columns'] = {'format': config['sft_data_format']}
        if config.get('training_backend') == 'unsloth' and (config.get('sft_packing') or config.get('sft_train_on_completions_only')):
            raise ValueError('This Unsloth runtime does not support the selected SFT packing/masking controls')
    model_source = config.get('base_model_path') or config.get('model_path')
    if stage != 'pretrain' and model_source:
        source = Path(model_source).expanduser()
        if not source.is_absolute():
            source = PROJECT_ROOT / source
        saved_config = source / 'config.json'
        if saved_config.is_file() and json.loads(saved_config.read_text()).get('model_type') == 'homellm_blueprint':
            if config.get('peft_variant','lora')!='lora':
                raise ValueError('Advanced adapters require a Hugging Face model')
            if stage == 'grpo' or config.get('training_backend') == 'unsloth' or config.get('tuning_method') == 'qlora':
                raise ValueError('Blueprint models support standard SFT/continual training; GRPO, Unsloth and QLoRA are not supported')
    if config.get('model_type') == 'home_moe' and not 1 <= config['num_experts_per_tok'] <= config['num_experts']:
        raise ValueError('num_experts_per_tok must be between 1 and num_experts')

    for key in ("batch_size", "gradient_accumulation", "hidden_size", "num_layers", "n_heads", "vocab_size", "seq_len", "num_epochs", "save_every", "log_every", "lora_r"):
        if config.get(key, 1) <= 0:
            raise ValueError(f"{key} must be positive")
    if config.get("learning_rate", 0) <= 0 or config.get("max_steps", 0) < 0 or config.get("warmup_steps", 0) < 0:
        raise ValueError("Invalid learning rate or step count")
    if config.get("training_mode") == "steps" and config.get("max_steps", 0) <= 0:
        raise ValueError("max_steps must be positive in steps mode")
    if stage == "pretrain" and config.get("model_type") in ("home", "gpt2", "home_moe"):
        if config["hidden_size"] % config["n_heads"]:
            raise ValueError("hidden_size must be divisible by n_heads")
        if config.get('model_type') != 'gpt2' and (config['hidden_size'] // config['n_heads']) % 2:
            raise ValueError('Rotary attention requires an even head dimension')
    if any(g < 0 for g in config.get("gpu_ids", [])):
        raise ValueError("gpu_ids must be non-negative")
    if stage == "grpo":
        if config.get('optimizer') not in ('adamw', 'adamw_8bit'):
            raise ValueError('GRPO supports adamw and adamw_8bit optimizers')
        if config.get('optimizer') == 'adamw_8bit' and config.get('parallel_mode', 'single') not in ('single', 'multi_gpu'):
            raise ValueError('GRPO with DeepSpeed/FSDP requires adamw')
        if config.get('training_mode') == 'epochs':
            raise ValueError('GRPO requires an explicit optimizer step budget (training_mode=steps)')
        for key in ('grpo_group_size', 'grpo_prompt_batch_size', 'grpo_train_batch_size', 'grpo_max_new_tokens', 'grpo_max_prompts'):
            if config.get(key, 0) <= 0:
                raise ValueError(f'{key} must be positive')
        if objective(config['grpo_algorithm']).mode == 'rollout' and config['grpo_train_batch_size'] > config['grpo_prompt_batch_size'] * config['grpo_group_size']:
            raise ValueError('GRPO train batch cannot exceed the number of generated completions per rollout')
        if config['grpo_group_size'] < 2 or config['grpo_temperature'] <= 0:
            raise ValueError('GRPO requires group size >= 2 and positive temperature')
        if config['grpo_kl_weight'] < 0 or not 0 < config['grpo_clip_eps_low'] < 1 or config['grpo_clip_eps_high'] <= 0:
            raise ValueError('Invalid GRPO KL/clipping parameters')
        if any(config.get(key, 0) < 0 for key in ('grpo_max_steps', 'grpo_max_optim_steps', 'grpo_learning_rate')):
            raise ValueError('GRPO step counts and learning rate must not be negative')
        if config.get('grpo_reward_fn') == 'custom' and not any(rule.get('enabled', True) for rule in config.get('grpo_reward_rules', [])):
            raise ValueError('Custom reward requires enabled grpo_reward_rules; dataset metadata alone is not an executable reward')
        config['llm_grpo_worker_version'] = 1 if config.get('parallel_mode', 'single') == 'single' and not (config.get('fp16_pure') and config.get('mixed_precision') == 'fp16') else 0
        if config.get('grpo_reward_recipe') or config.get('grpo_reward_fn') in EXTENSIONS or config.get('grpo_secondary_reward'):
            if not config['llm_grpo_worker_version']:
                raise ValueError('Scalar rewards require single-device native training without pure FP16')
            if config.get('grpo_reward_rules'):
                raise ValueError('Scalar rewards cannot be combined with grpo_reward_rules')
        if not config['llm_grpo_worker_version'] and objective(config['grpo_algorithm']).native_only:
            raise ValueError('This objective requires single-device native training without pure FP16')
        if config.get('policy_turns', 1) > 1 and (
            not config['llm_grpo_worker_version'] or not objective(config['grpo_algorithm']).lookup
        ):
            raise ValueError('Multi-turn lookup requires native GRPO or NGU')
        if config['llm_grpo_worker_version'] == 1:
            configure_native_policy(config)
            validate_native_policy(config)
        if config['llm_grpo_worker_version'] == 0 and config.get('training_backend') == 'unsloth':
            raise ValueError('Native Unsloth GRPO supports one selected GPU with standard AMP (disable fp16_pure)')

    if stage == "grpo" and config.get("resume_from_checkpoint"):
        from backend.services.llm_native_trainer import complete_checkpoint
        if config.get('llm_grpo_worker_version') != 1 or not complete_checkpoint(config['resume_from_checkpoint']):
            raise ValueError('Resume requires a complete native LLM GRPO checkpoint; legacy/TRL checkpoints are incompatible')
    if config.get("resume_from_checkpoint"):
        config["resume_from_checkpoint"] = _resolve_existing_path(config["resume_from_checkpoint"], label="checkpoint")

    if stage == "grpo" and config.get('llm_grpo_worker_version') == 0 and config.get("grpo_group_size", 8) < 8:
        raise ValueError("This GRPO runtime requires grpo_group_size >= 8")

    # React uses dataset_path; legacy workers use data_path.
    dataset_path = config.get("data_path") or config.get("dataset_path")
    if dataset_path:
        resolved = _resolve_existing_path(dataset_path, label="dataset_path")
        config["data_path"] = resolved
        config["dataset_path"] = resolved
    if stage == 'pretrain' and config.get('model_type') == 'blueprint' and config.get('val_data_path'):
        if not dataset_path:
            raise ValueError('Choose a training dataset')
        holdout = Path(_resolve_existing_path(config['val_data_path'], label='validation dataset'))
        if not holdout.is_file() or holdout.samefile(config['data_path']):
            raise ValueError('Choose a separate validation file')
        if config['parallel_mode'] != 'single':
            raise ValueError('Blueprint file validation requires a single device')
        config['val_data_path'] = str(holdout)

    # React often writes model_path; legacy fine-tune/RL workers expect base_model_path.
    model_path = config.get("base_model_path") or config.get("model_path")
    if model_path and stage in ("sft", "continual_pretrain", "grpo"):
        config["base_model_path"] = model_path
        config["model_path"] = model_path

    if stage in ("pretrain", "sft", "continual_pretrain") and not config.get("data_path"):
        raise ValueError(f"{stage} requires dataset_path")

    if stage in ("sft", "continual_pretrain", "grpo") and not config.get("base_model_path"):
        raise ValueError(f"{stage} requires base_model_path/model_path")

    if stage in ("sft", "continual_pretrain"):
        config["base_model_path"] = _resolve_existing_path(config["base_model_path"], label="base model (download it in Models first)")
        config["model_path"] = config["base_model_path"]
        model_config = Path(config['base_model_path']) / 'config.json'
        if model_config.is_file():
            saved = json.loads(model_config.read_text())
            capacity = saved.get('max_position_embeddings') or saved.get('n_positions')
            if isinstance(capacity, int) and config['seq_len'] > capacity:
                raise ValueError(f'seq_len exceeds the base model context length ({capacity})')

    if stage == "grpo":
        grpo_path = config.get("grpo_dataset_path") or config.get("data_path")
        if not grpo_path:
            raise ValueError("grpo requires dataset_path")
        if grpo_path:
            resolved = _resolve_existing_path(grpo_path, label="grpo_dataset_path")
            config["grpo_dataset_path"] = resolved
            config["data_path"] = resolved

        if config.get('val_data_path'):
            config['val_data_path'] = _resolve_existing_path(config['val_data_path'], label='validation dataset')
        validate_holdout(config)

    # Worker expects seq_len under this exact name.
    config["seq_len"] = int(config.get("seq_len") or config.get("sft_max_seq_length") or 2048)
    config["epochs"] = int(config.get("epochs") or config.get("num_epochs") or 1)
    config["num_epochs"] = int(config.get("num_epochs") or config.get("epochs") or 1)
    config["lr_schedule"] = config.get("lr_schedule") or config.get("lr_scheduler") or "cosine"
    config["lr_scheduler"] = config["lr_schedule"]
    if config['lr_scheduler'] not in ('cosine', 'linear', 'constant_with_warmup', 'cosine_with_restarts', 'constant'):
        raise ValueError('Unsupported lr_scheduler')
    config["hidden_size"] = int(config.get("hidden_size") or 512)
    config["num_layers"] = int(config.get("num_layers") or 8)
    config["n_heads"] = int(config.get("n_heads") or config.get("num_heads") or 8)
    config["num_heads"] = int(config.get("num_heads") or config.get("n_heads") or 8)
    config["use_flash_attention"] = bool(config.get("use_flash_attention", config.get("flash_attention", True)))
    config["use_liger"] = bool(config.get("use_liger", config.get("liger_kernel", False)))
    config["grad_checkpoint"] = bool(config.get("grad_checkpoint", config.get("gradient_checkpointing", False)))
    config["lora_r"] = int(config.get("lora_r") or config.get("lora_rank") or 32)
    config["lora_rank"] = int(config.get("lora_rank") or config.get("lora_r") or 32)
    if config.get("use_lora") and config.get("tuning_method") in ("", "full", None):
        config["tuning_method"] = "lora"
    if config.get("tuning_method") in ("lora", "qlora"):
        config["use_lora"] = True
    config["training_backend"] = str(config.get("training_backend") or "models-at-home").replace("_", "-")

    # Worker expects betas as a [beta1, beta2] list; the UI sends "0.9,0.95".
    betas = config.get("betas")
    try:
        parts = [float(x.strip()) for x in betas.split(",")] if isinstance(betas, str) else list(betas)
        if len(parts) != 2 or any(not 0 <= x < 1 for x in parts):
            raise ValueError
    except (ValueError, TypeError):
        raise ValueError("betas must contain two numbers in [0, 1)")
    config["betas"] = parts

    config["weight_decay"] = float(config.get("weight_decay", 0.1))
    config["min_lr_ratio"] = float(config.get("min_lr_ratio", 0.0) or 0.0)
    config["liger_fused_ce"] = bool(config.get("liger_fused_ce", True))
    config["fp16_pure"] = bool(config.get("fp16_pure", False))

    # Epochs vs steps: the worker uses max_steps only when it is truthy, and
    # otherwise derives the schedule from epochs. Honour the UI's explicit mode.
    if config.get("training_mode") == "epochs":
        config["max_steps"] = 0

    if stage == "grpo":
        config['use_4bit'] = config.get('tuning_method') == 'qlora'
        config['use_8bit'] = False
        config["grpo_learning_rate"] = float(config.get("grpo_learning_rate") or config.get("learning_rate") or 5e-6)
        config["learning_rate"] = config["grpo_learning_rate"]
        grpo_steps = int(
            config.get("grpo_max_optim_steps")
            or config.get("grpo_max_steps")
            or config.get("max_steps")
            or 0
        )
        if grpo_steps > 0:
            config["grpo_max_optim_steps"] = grpo_steps
            config["grpo_max_steps"] = grpo_steps
            config["max_steps"] = grpo_steps
        if (config.get("grpo_reward_fn") and config["grpo_reward_fn"] not in EXTENSIONS
                and not config.get("grpo_reward_recipe") and not config.get("grpo_secondary_reward") and not config.get("grpo_reward_rules")):
            reward_fn = str(config.get("grpo_reward_fn"))
            config["grpo_reward_rules"] = [{"type": reward_fn}]

    from backend.services.peft_methods import normalize
    normalize(config)
    normalize_optimizer(config)


def _raise_if_exited_early(proc: subprocess.Popen, run_dir: Path) -> None:
    """Catch immediate subprocess failures before telling the UI the run started."""
    code = None
    for _ in range(10):
        time.sleep(0.2)
        code = proc.poll()
        if code is not None:
            break
    if code is None or code == 0:
        return

    stderr = run_dir / "stderr.log"
    detail = f"Training process exited immediately with code {code}"
    if stderr.exists():
        tail = stderr.read_text(errors="ignore")[-2000:].strip()
        if tail:
            detail = f"{detail}: {tail}"

    metrics_path = run_dir / "metrics.json"
    if metrics_path.exists():
        try:
            metrics = json.loads(metrics_path.read_text())
            metrics["status"] = "error"
            metrics["error"] = detail
            metrics_path.write_text(json.dumps(metrics, indent=2))
        except Exception:
            pass

    raise HTTPException(500, detail)
