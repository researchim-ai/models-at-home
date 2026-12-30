"""Isolated SGLang offline engine using the Studio JSON-lines rollout protocol."""

import json
import sys


def generate(engine, request, adapter):
    params = request['sampling_params']
    sample = dict(
        temperature=params['temperature'],
        max_new_tokens=params['max_tokens'],
        top_p=params['top_p'],
        top_k=params['top_k'],
        n=params['n'],
        sampling_seed=params['seed'],
        no_stop_trim=True,
    )
    if params.get('stop_token_ids'):
        sample['stop_token_ids'] = params['stop_token_ids']
    groups = []
    for prompt in request['prompts']:
        rows = engine.generate(
            input_ids=prompt['prompt_token_ids'],
            sampling_params=sample,
            return_logprob=bool(params.get('logprobs')),
            lora_path=adapter,
        )
        outputs = []
        for row in rows if isinstance(rows, list) else [rows]:
            ids = row['output_ids']
            values = None
            if params.get('logprobs'):
                records = row['meta_info']['output_token_logprobs']
                if [record[1] for record in records] != ids:
                    raise ValueError('SGLang log probabilities do not match generated tokens')
                values = [record[0] for record in records]
            outputs.append(dict(text=row.get('text', ''), token_ids=ids, sampled_logps=values))
        groups.append(dict(outputs=outputs))
    return groups


def checked(response):
    success = (
        response.get('success') if isinstance(response, dict) else getattr(response, 'success', None)
    )
    if success is not True:
        raise RuntimeError(f'SGLang adapter operation failed: {response}')


def main():
    out = sys.stdout
    sys.stdout = sys.stderr

    def send(**data):
        print(json.dumps(data, allow_nan=False), file=out, flush=True)

    engine = None
    adapter = None
    try:
        from sglang import Engine

        cfg = json.loads(sys.stdin.readline())
        engine = Engine(
            model_path=cfg['model_path'],
            dtype=cfg['dtype'],
            trust_remote_code=False,
            context_length=cfg['max_model_len'],
            mem_fraction_static=cfg['gpu_memory_utilization'],
            enable_lora=True,
            max_lora_rank=cfg['max_lora_rank'],
            lora_target_modules=['all'],
            max_loras_per_batch=1,
            disable_cuda_graph=True,
            enable_deterministic_inference=True,
        )
        send(status='ready')
        for line in sys.stdin:
            req = json.loads(line)
            if req['cmd'] == 'shutdown':
                break
            if req['cmd'] == 'set_lora':
                if adapter:
                    checked(engine.unload_lora_adapter(lora_name=adapter))
                adapter = req['lora_name']
                checked(engine.load_lora_adapter(lora_name=adapter, lora_path=req['lora_path']))
                send(status='ok')
            elif req['cmd'] == 'generate' and adapter:
                send(status='ok', outputs=generate(engine, req, adapter))
            else:
                raise ValueError('Expected set_lora before generate')
    except Exception as exc:
        send(status='error', error=str(exc))
    finally:
        if engine is not None:
            engine.shutdown()


if __name__ == '__main__':
    main()
