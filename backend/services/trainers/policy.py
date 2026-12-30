"""Inputs and native policy configuration shared by text and vision rollouts."""

import copy
import inspect
from functools import lru_cache


def native_config(config):
    """Use the exact configuration contract consumed by homellm's RL losses."""
    from homellm.training.rl.legacy_config import GRPOConfig

    from backend.services.posttraining import objective

    policy = objective(config['grpo_algorithm'])
    algorithm = policy.base
    rl = GRPOConfig(
        algorithm=algorithm,
        group_size=config['grpo_group_size'],
        max_new_tokens=config['grpo_max_new_tokens'],
        temperature=config['grpo_temperature'],
        clip_eps_low=config['grpo_clip_eps_low'],
        clip_eps_high=config['grpo_clip_eps_high'],
        kl_weight=config['grpo_kl_weight'],
        max_refill_rounds=config.get('grpo_max_refill_rounds', 3),
        overlong_buffer=config.get('grpo_overlong_buffer', 0),
        overlong_penalty=config.get('grpo_overlong_penalty', -1.0),
        sdpo_success_threshold=config.get('sdpo_success_threshold', 0.5),
        sdpo_alpha=config.get('sdpo_alpha', 0.5),
        sdpo_loss_weight=config.get('sdpo_loss_weight', 1.0),
        liger_fused_grpo=False,
        use_liger=False,
    )
    rl.policy_params = policy.resolve(config.get('policy_params', {}))
    rl.ngu_threshold = config.get('ngu_threshold', .5)
    rl.preference_beta = config.get('preference_beta')
    rl.preference_margin = config.get('preference_margin')
    return rl


# These processor tensors are concatenated along the leading axis. For Qwen
# this repeats all patches and all image grids in prompt order, not each patch.
_BATCHABLE_KEYS = {
    'input_ids',
    'attention_mask',
    'token_type_ids',
    'mm_token_type_ids',
    'pixel_values',
    'image_grid_thw',
    'image_sizes',
    'pixel_attention_mask',
    'cross_attention_mask',
    'aspect_ratio_ids',
    'aspect_ratio_mask',
}


def scoring_batches(inputs, completions, limit):
    """Bucket by exact length so EOS, attention and rotary positions need no padding."""
    if not isinstance(limit, int) or not 1 <= limit <= 4:
        raise ValueError('Scoring batch size must be between 1 and 4')
    if limit == 1 or not inputs.keys() <= _BATCHABLE_KEYS or any(v.ndim == 0 for v in inputs.values()):
        for index in range(len(completions)):
            yield [index]
        return
    buckets = {}
    for index, completion in enumerate(completions):
        buckets.setdefault(len(completion), []).append(index)
    for length, indices in buckets.items():
        # Bound temporary activations even when generation groups are large.
        width = max(1, min(limit, 2048 // (inputs['input_ids'].size(1) + length)))
        for start in range(0, len(indices), width):
            yield indices[start : start + width]


def scoring_inputs(inputs, actions):
    """Build a dense batch of equally long responses to a single prompt."""
    import torch

    count = len(actions)
    if count > 1:
        inputs = {key: value.repeat(count, *([1] * (value.ndim - 1))) for key, value in inputs.items()}
    sequences = torch.cat((inputs['input_ids'], torch.stack(actions)), dim=1)
    return sequence_inputs(inputs, sequences)


def sequence_inputs(prompt_inputs, sequence):
    """Preserve processor vision tensors while appending generated text tokens."""
    import torch

    result = dict(prompt_inputs)
    extra = sequence.shape[-1] - prompt_inputs['input_ids'].shape[-1]
    if extra < 0:
        raise ValueError('Completion sequence is shorter than the image prompt')
    result['input_ids'] = sequence
    prompt_mask = prompt_inputs.get('attention_mask')
    if prompt_mask is None:
        prompt_mask = torch.ones_like(prompt_inputs['input_ids'])
    result['attention_mask'] = torch.cat(
        [prompt_mask, prompt_mask.new_ones((sequence.size(0), extra))], dim=1
    )
    for key in ('token_type_ids', 'mm_token_type_ids'):
        if key in result:
            result[key] = torch.cat(
                [result[key], result[key].new_zeros((sequence.size(0), extra))], dim=1
            )
    if 'cross_attention_mask' in result:
        mask = result['cross_attention_mask']
        result['cross_attention_mask'] = torch.cat(
            [mask, mask[:, -1:].expand(-1, extra, *mask.shape[2:])], dim=1
        )
    if 'position_ids' in result:
        raise ValueError('Explicit processor position_ids require a model-specific VLM adapter')
    return result


def split_completions(sequences, prompt_length, eos_token_id):
    """Retain the first EOS even if it is also PAD. Inspect all token IDs in one transfer."""
    eos = set(eos_token_id) if isinstance(eos_token_id, (tuple, list)) else {eos_token_id}
    suffix = sequences[:, prompt_length:]
    if not suffix.numel():
        raise ValueError('Completion has no policy actions')
    result = []
    for row, tokens in zip(suffix, suffix.tolist(), strict=True):
        length = next((i + 1 for i, token in enumerate(tokens) if token in eos), len(tokens))
        result.append(row[:length])
    return result


@lru_cache(maxsize=64)
def _supports_tail_logits(forward):
    # A generic **kwargs is not evidence that the underlying model supports this.
    try:
        return 'logits_to_keep' in inspect.signature(forward).parameters
    except (TypeError, ValueError):
        return False


def selected_log_probs(model, inputs, completion_length):
    """Native-policy probabilities of the same sampled actions, with their pixels."""

    if not 0 < completion_length < inputs['input_ids'].shape[-1]:
        raise ValueError('Expected a nonempty prompt and completion')
    # The final prompt token predicts the first action. No earlier logits contribute.
    options = {}
    # PEFT forwards extra kwargs to the wrapped language model. Inspect that
    # implementation, but still call the wrapper so LoRA remains active.
    base = (
        model.get_base_model()
        if hasattr(model, 'peft_config') and hasattr(model, 'get_base_model')
        else model
    )
    if _supports_tail_logits(getattr(type(base), 'forward', None)):
        options['logits_to_keep'] = completion_length + 1
    output = model(**inputs, use_cache=False, **options)
    logits = output.logits[:, -(completion_length + 1) : -1]
    targets = inputs['input_ids'][:, -completion_length:]
    return selected_tokens(logits, targets)


def _gather_log_probs(logits, targets):
    return logits.float().log_softmax(-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)


@lru_cache(maxsize=1)
def _chunked_log_probs():
    # Keep module import cheap for the API process, which may have no PyTorch.
    import torch

    class ChunkedLogProbs(torch.autograd.Function):
        @staticmethod
        def forward(ctx, logits, targets, width):
            ctx.save_for_backward(logits, targets)
            ctx.width = width
            return torch.cat([
                _gather_log_probs(logits[:, i:i+width], targets[:, i:i+width])
                for i in range(0, logits.size(1), width)
            ], dim=1)

        @staticmethod
        def backward(ctx, upstream):
            logits, targets = ctx.saved_tensors
            gradient = torch.empty_like(logits)
            # d log p(y) / dz = one_hot(y) - softmax(z). Write into one buffer
            # to avoid allocating a full-size slice gradient for every block.
            for i in range(0, logits.size(1), ctx.width):
                block = slice(i, i + ctx.width)
                index = targets[:, block, None]
                scale = upstream[:, block, None]
                probabilities = torch.softmax(logits[:, block], dim=-1, dtype=torch.float32)
                if torch.is_grad_enabled():
                    delta = (-probabilities).scatter_add(-1, index, torch.ones_like(scale))
                    gradient[:, block] = delta * scale
                else:
                    probabilities.mul_(-scale).scatter_add_(-1, index, scale)
                    gradient[:, block].copy_(probabilities)
            return gradient, None, None

    return ChunkedLogProbs


def selected_tokens(logits, targets, max_elements=8_388_608):
    """Bound FP32 softmax intermediates without changing the model forward or token order."""
    width = max(1, max_elements // (logits.shape[0] * logits.shape[-1]))
    if logits.shape[1] <= width:
        return _gather_log_probs(logits, targets)
    return _chunked_log_probs().apply(logits, targets, width)


def teacher_messages(prompt, successful_solution):
    messages = copy.deepcopy(prompt)
    suffix = (
        '\nHere is a successful solution for reference:\n'
        + successful_solution
        + '\nNow solve the original problem.'
    )
    content = messages[-1]['content']
    if isinstance(content, list):
        content.append({'type': 'text', 'text': suffix})
    else:
        messages[-1]['content'] = str(content) + suffix
    return messages
