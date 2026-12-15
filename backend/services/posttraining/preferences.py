"""Preference objectives operate on adjacent chosen/rejected rows. Import Torch lazily."""


class PreferenceLoss:
    mode = 'pairs'
    reference = False
    beta_label = "β"
    beta_max = 2.0
    uses_margin = False
    beta = 0.1
    margin = 0.0
    mean = False

    def __init__(self, model, rl):
        self.beta = getattr(rl, 'preference_beta', None) or self.beta
        margin = getattr(rl, 'preference_margin', None)
        if margin is not None:
            self.margin = margin

    def __call__(self, log_probs, batch):
        mask = batch.action_mask
        if log_probs.ndim != 2 or mask.shape != log_probs.shape:
            raise ValueError('Expected [responses, tokens] and matching completion masks')

        def reduce(values):
            total = values.float().masked_fill(~mask.bool(), 0).sum(-1)
            return total / mask.sum(-1).clamp_min(1) if self.mean else total

        scores = reduce(log_probs)
        if self.mode == 'teacher':
            return -scores.mean(), {}
        if scores.numel() % 2:
            raise ValueError('Expected one rejected response for each chosen response')
        if self.reference:
            if batch.log_probs_ref is None:
                raise ValueError('A frozen reference is required for this method')
            scores = scores - reduce(batch.log_probs_ref.detach())
        chosen, rejected = scores.reshape(-1, 2).unbind(1)
        loss, gap = self.pair(chosen, rejected)
        return loss.mean(), {
            'preference_gap': gap.detach().mean(),
            'preference_accuracy': (gap.detach() > 0).float().mean(),
        }


def prepare_example(record, mode):
    """Validate the row and keep both responses outside the prompt."""
    if mode not in ('pairs', 'teacher'):
        return record, None
    keys = ('teacher_response',) if mode == 'teacher' else ('chosen', 'rejected')
    answers = []
    for key in keys:
        value = record.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f'Expected a nonempty string in {key}')
        answers.append(value.strip())
    if len(set(answers)) != len(answers):
        raise ValueError('chosen and rejected must differ')
    prompt = record.get('prompt') or record.get('question')
    if not isinstance(prompt, str) or not prompt.strip() or 'messages' in record:
        raise ValueError('Expected a string prompt or question, without messages')
    # Convert to the existing prompt/assistant schema for both processors.
    row = {
        k: v
        for k, v in record.items()
        if k
        not in (
            'question',
            'answer',
            'completion',
            'response',
            'output',
            'conversations',
            'caption',
            *keys,
        )
    }
    return {**row, 'prompt': prompt, 'answer': answers[0]}, answers


def answer_tokens(tokenizer, answers):
    """Include one EOS. Reject pairs that collapse to the same token IDs."""
    tokens = tokenizer(answers, add_special_tokens=False)['input_ids']
    eos = tokenizer.eos_token_id
    for ids in tokens:
        if not ids:
            raise ValueError('Empty tokenized response')
        if eos is not None and ids[-1] != eos:
            ids.append(eos)
    if len(tokens) == 2 and tokens[0] == tokens[1]:
        raise ValueError('chosen and rejected have identical token IDs')
    return tokens
