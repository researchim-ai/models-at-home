"""Multimodal adapters for homellm native RL algorithms; no TRL trainer."""
from __future__ import annotations

# Keep the original public imports available to existing integrations.
from backend.services.datasets.vision import prompt_and_answer
from backend.services.rewards.vision import completion_text, reward_function
from backend.services.trainers.policy import native_config, selected_log_probs, sequence_inputs, teacher_messages


def run(config, metrics):
    try:
        _run(config, metrics)
    except Exception as exc:
        import traceback
        metrics.update(status='error', error=str(exc) + '\n' + traceback.format_exc())
        raise


def _run(config, metrics):
    from backend.services.vlm_native_trainer import NativeVLMTrainer
    NativeVLMTrainer(config, metrics).train()
