"""Accelerator choices that must be made before importing model libraries."""
from importlib import import_module
import os


def prepare_worker(config, *, return_logits=False):
    if config.get('training_backend') == 'unsloth':
        if config.get('deterministic_training'):
            # Compiled vision blocks can follow different reduction paths across
            # independent worker processes. Keep Unsloth adapters and train eagerly.
            os.environ['UNSLOTH_COMPILE_DISABLE'] = '1'
        elif config.get('stage')=='vlm_grpo' and (
            config.get('policy_auto_scoring') or config.get('grpo_scoring_batch_size',1)>1
        ):
            # Unsloth 2026.11.12 + Qwen3-VL BF16: compiled batch scoring can differ after
            # restart even with identical actions and RNG. Keep adapter and vision patches.
            os.environ.setdefault('UNSLOTH_COMPILE_DISABLE','1')
        if return_logits:
            os.environ['UNSLOTH_RETURN_LOGITS'] = '1'
        import_module('unsloth')


def validate_text_backend(config):
    if config.get('training_backend') != 'unsloth':
        return
    if config.get('optimizer') not in ('adamw', 'adamw_8bit'):
        raise ValueError('This Unsloth runtime supports adamw and adamw_8bit optimizers')
    if config['stage'] not in ('sft', 'grpo'):
        raise ValueError('Unsloth is only supported for SFT and GRPO')
    if config['stage'] == 'sft' and config.get('resume_from_checkpoint'):
        raise ValueError('This Unsloth runtime does not support checkpoint resume')


def configure_native_policy(config):
    # The policy objective needs token log probabilities, not fused CE.
    config.update(use_liger=False, liger_kernel=False, liger_fused_ce=False, lora_dropout=0.0)
