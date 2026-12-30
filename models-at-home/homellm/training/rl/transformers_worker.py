"""One local Transformers replica per rollout device, using the Studio JSON-lines protocol."""

import json
import os
import sys


class SelectedTokens:
    """Gather the chosen log probability at the next decode step. Keep only one logits matrix."""

    def __init__(self):
        self.last = None
        self.values = []

    def record(self, ids):
        if self.last is not None:
            import torch.nn.functional as F

            self.values.append(-F.cross_entropy(self.last.float(), ids[:, -1], reduction='none'))
            self.last = None

    def __call__(self, input_ids, scores):
        self.record(input_ids)
        self.last = scores
        return scores


def generate(model, prompt, params):
    import torch
    from transformers import GenerationConfig

    ids = torch.tensor([prompt['prompt_token_ids']], device=model.device, dtype=torch.long)
    stop = params.get('stop_token_ids') or []
    if params.get('logprobs') and params['temperature'] != 1.0:
        raise ValueError('Selected-token probabilities require untempered sampling')
    collector = SelectedTokens() if params.get('logprobs') else None
    # Match the trainer distribution, ignoring any model-specific repetition or top-k defaults.
    generation = GenerationConfig(
        max_new_tokens=params['max_tokens'],
        num_return_sequences=params['n'],
        do_sample=True,
        temperature=params['temperature'],
        top_p=1.0,
        top_k=0,
        eos_token_id=stop or None,
        pad_token_id=stop[0] if stop else 0,
        use_cache=True,
        return_dict_in_generate=False,
    )
    with torch.inference_mode():
        generated = model.generate(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            generation_config=generation,
            logits_processor=[collector] if collector else None,
        )
        logps = None
        if collector:
            collector.record(generated)
            logps = torch.stack(collector.values, dim=1).cpu().tolist()
    outputs = []
    for i, tokens in enumerate(generated[:, ids.size(1) :].tolist()):
        length = next((j + 1 for j, t in enumerate(tokens) if t in stop), len(tokens))
        outputs.append(
            {'token_ids': tokens[:length], 'sampled_logps': logps[i][:length] if logps else None}
        )
    return {'outputs': outputs}


def replace_adapter(model, path):
    from peft import PeftModel, set_peft_model_state_dict
    from peft.utils.save_and_load import load_peft_weights

    if not isinstance(model, PeftModel):
        return PeftModel.from_pretrained(model, path, is_trainable=False, local_files_only=True).eval()
    result = set_peft_model_state_dict(model, load_peft_weights(path, device='cpu'))
    if result.unexpected_keys or any(
        'lora_' in k or 'modules_to_save' in k for k in result.missing_keys
    ):
        raise ValueError('LoRA snapshot does not match the rollout replica')
    return model.eval()


def main():
    out = sys.stdout
    sys.stdout = sys.stderr

    def send(**data):
        print(json.dumps(data, allow_nan=False), file=out, flush=True)

    try:
        import torch
        from transformers import AutoModelForCausalLM

        cfg = json.loads(sys.stdin.readline())
        if cfg.get('deterministic'):
            os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
            torch.use_deterministic_algorithms(True)
        if not torch.cuda.is_available():
            raise RuntimeError('No CUDA device available for the rollout model')
        model = AutoModelForCausalLM.from_pretrained(
            cfg['model_path'],
            dtype=getattr(torch, cfg['dtype']),
            device_map={'': 0},
            local_files_only=True,
            trust_remote_code=False,
            attn_implementation='sdpa',
        ).eval()
        adapter = None
        send(status='ready')
        for line in sys.stdin:
            req = json.loads(line)
            if req['cmd'] == 'shutdown':
                break
            if req['cmd'] == 'set_lora':
                model = replace_adapter(model, req['lora_path'])
                adapter = req['lora_name']
                send(status='ok')
            elif req['cmd'] == 'generate' and adapter:
                params = req['sampling_params']
                torch.manual_seed(params['seed'])
                send(status='ok', outputs=[generate(model, p, params) for p in req['prompts']])
            else:
                raise ValueError('Expected set_lora before generate')
    except Exception as exc:  # noqa: BLE001 - return worker failures over the JSON protocol
        send(status='error', error=f'Transformers rollout: {exc}')


if __name__ == '__main__':
    main()
