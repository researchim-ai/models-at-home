"""One update per example, no stale rollouts. Run in its own Python process."""
import json
import random
import sys
import time
from pathlib import Path
from backend.paths import atomic_json
from .config import Settings, prepare
from .objectives import objective


def device(c):
    import torch
    if c.device == 'cuda':
        if c.gpu >= torch.cuda.device_count():
            raise ValueError(f'CUDA device {c.gpu} is unavailable')
        torch.cuda.set_device(c.gpu)
    return torch.device(c.device)


def memory_plan(c, dev, dtype):
    """Estimate resident tensors from checkpoint headers without materializing weights."""
    import torch
    from backend.services.weight_headers import elements

    width = torch.empty((), dtype=dtype).element_size()
    # Full updates keep FP32 weights, gradients and two Adam moments.
    need = elements(c.teacher)*width + elements(c.student)*(width if c.tuning=='lora' else 16)
    if dev.type=='cuda':
        free = torch.cuda.mem_get_info()[0]
    else:
        import psutil
        free = psutil.virtual_memory().available
    if need > free:
        raise ValueError(f'Model and optimizer estimate {need/2**30:.2f} GiB exceeds available {free/2**30:.2f} GiB')
    return dict(base_gib=round(need/2**30, 2), free_gib=round(free/2**30, 2))


def sample(c, student, teacher, prefix, tok):
    """Incremental decoding with independent caches and no sampling filters."""
    import torch

    ids, caches, tokens = prefix, {}, []
    mix = c.mix if c.method == 'minillm' else 0.

    def predict(model):
        out = model(input_ids=ids, past_key_values=caches.get(model), use_cache=True)
        if out.past_key_values is None:
            raise ValueError('On-policy distillation requires KV caching')
        caches[model] = out.past_key_values
        return out.logits[:, -1, :len(tok)].float().softmax(-1)

    with torch.no_grad():
        for _ in range(c.max_new_tokens):
            probs = predict(student)
            if mix:
                probs = probs.lerp(predict(teacher), mix)
            ids = torch.multinomial(probs, 1)
            tokens.append(ids)
            if ids.item() == tok.eos_token_id:
                break
    return torch.cat(tokens, dim=1)


def run(c, output, metrics, check=False):
    import torch
    from transformers import AutoModelForCausalLM

    dev = device(c)
    tok, rows = prepare(c)
    dtype = torch.bfloat16 if dev.type=='cuda' and torch.cuda.is_bf16_supported() else torch.float32
    memory = memory_plan(c, dev, dtype)
    if check:
        return dict(**memory, rows=len(rows), vocab=len(tok), device=torch.cuda.get_device_name() if dev.type=='cuda' else 'CPU')
    torch.manual_seed(c.seed)
    rng = random.Random(c.seed)

    def load(path, precision):
        model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, trust_remote_code=False,
                                                    use_safetensors=True, dtype=precision)
        return model.to(dev).eval()

    teacher = load(c.teacher, dtype).requires_grad_(False)
    student = load(c.student, dtype if c.tuning == 'lora' else torch.float32)
    if c.tuning == 'lora':
        from peft import get_peft_model, LoraConfig
        student = get_peft_model(student, LoraConfig(task_type='CAUSAL_LM', r=8, lora_alpha=16,
                                                   target_modules='all-linear', lora_dropout=0.))
    # Keep dropout disabled so the gradient uses the same policy as sampling.
    student.eval()
    parameters = [p for p in student.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=c.learning_rate, weight_decay=0.)
    start = time.monotonic()
    stats = dict(status='running', total_steps=c.max_steps, learning_rate=c.learning_rate,
                 trainable_parameters=sum(p.numel() for p in parameters), method=c.method,
                 steps_history=[], loss_history=[], kl_history=[], grad_norm_history=[])
    # Fixed training prefixes make before/after KL comparable across changing rollouts.
    probes = rows[:8]

    @torch.no_grad()
    def probe():
        scores = []
        for prefix, _ in probes:
            ids = torch.tensor([prefix], device=dev)
            def distribution(model):
                return model(input_ids=ids, use_cache=False).logits[0,-1,:len(tok)].float().log_softmax(-1)
            p, q = distribution(teacher), distribution(student)
            scores.append((p.exp()*(p-q)).sum())
        return torch.stack(scores).mean().item()

    stats['probe_before'] = probe()
    for index in range(c.max_steps):
        if index % len(rows) == 0:
            rng.shuffle(rows)
        prompt, response = rows[index % len(rows)]
        prefix = torch.tensor([prompt], device=dev)
        optimizer.zero_grad(set_to_none=True)
        target = torch.tensor([response], device=dev) if response else sample(c, student, teacher, prefix, tok)
        inputs = torch.cat((prefix, target[:, :-1]), dim=1)

        def logits(model):
            return model(input_ids=inputs, use_cache=False).logits[0, len(prompt)-1:, :len(tok)]

        with torch.no_grad():
            reference = logits(teacher)
        loss, kl, agreement = objective(c.method, logits(student), reference, target[0], c.temperature, c.mix)
        if not torch.isfinite(loss):
            raise ValueError('Non-finite distillation loss')
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
        optimizer.step()
        stats.update(step=index+1, loss=loss.item(), kl_divergence=kl.item(), grad_norm=norm.item(),
                     token_agreement=agreement.item(), response_tokens=target.numel(), elapsed_seconds=time.monotonic()-start)
        for key, field in [('steps','step'),('loss','loss'),('kl','kl_divergence'),('grad_norm','grad_norm')]:
            history = stats[key+'_history']
            history.append(stats[field])
            del history[:-500]
        atomic_json(metrics, stats)
        print(index+1, 'loss', stats['loss'], 'KL', stats['kl_divergence'], flush=True)
        del reference, loss

    stats['probe_after'] = probe()
    print('Fixed-prefix KL',stats['probe_before'],'->',stats['probe_after'],flush=True)
    staging = output / 'saving'
    student.save_pretrained(staging, safe_serialization=True)
    tok.save_pretrained(staging)
    staging.rename(output / 'final_model')
    stats.update(status='completed', export_path=str(output / 'final_model'))
    atomic_json(metrics, stats)
    return stats


def main(mode, settings, output, metrics):
    try:
        c = Settings.model_validate(json.loads(settings.read_text())).local()
        result = run(c, output, metrics, check=mode=='check')
        print(json.dumps(result if mode=='check' else result['export_path']))
    except Exception as exc:
        if mode == 'train':
            stats = json.loads(metrics.read_text()) if metrics.exists() else {}
            atomic_json(metrics, dict(stats, status='error', error=str(exc)))
        raise


if __name__ == '__main__':
    if sys.argv[1] == '--check':
        print(json.dumps(run(Settings.model_validate_json(sys.stdin.read()).local(), None, None, check=True)))
        sys.exit(0)
    root = Path(sys.argv[1])
    main('train', root/'settings.json', Path(json.loads((root/'config.json').read_text())['output_dir']), root/'metrics.json')
