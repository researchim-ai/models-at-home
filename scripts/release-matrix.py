"""Offline release checks. Execute each accelerator in a fresh interpreter."""
import argparse
import importlib.metadata
import json
import os
import math
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--output', type=Path, default=ROOT / 'release' / 'validation')
    parser.add_argument('--extended', action='store_true', help='Also run QLoRA cases')
    parser.add_argument('--kind', choices=['llm','vlm'])
    args = parser.parse_args()
    if args.gpu < 0:
        parser.error('GPU index must be nonnegative')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=str(args.gpu),
               HF_HUB_OFFLINE='1', OMP_NUM_THREADS='2', PYTHONPATH=os.pathsep.join(map(str, [ROOT, ROOT/'models-at-home'])))
    env.pop('PYTHONOPTIMIZE', None)
    report = dict(gpu=args.gpu, python=sys.version.split()[0], versions={}, cases=[],
                  scope='Tiny random Qwen3 and Qwen3-VL. Checks mechanics, not model quality.')
    for name in ['torch','transformers','peft','unsloth','liger-kernel']:
        try:
            report['versions'][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            report['versions'][name] = None
    pending = output / 'matrix.json'
    pending.write_text(json.dumps({**report, 'status':'running'}, indent=2))
    for kind in ([args.kind] if args.kind else ['llm', 'vlm']):
        for backend in ['transformers','unsloth']:
            for method in (['lora','qlora'] if args.extended else ['lora']):
                for stage in ['sft','grpo']:
                    case = '-'.join([kind, backend, method, stage])
                    print(case, flush=True)
                    script = 'smoke-vlm.py' if kind == 'vlm' else 'smoke-llm-unsloth.py'
                    result = output / (case+'.json')
                    result.unlink(missing_ok=True)
                    cmd = [sys.executable, str(ROOT/'scripts'/script), '--stage', ('vlm_' if kind=='vlm' else '')+stage,
                           '--method',method,'--backend',backend,'--gpu-id',str(args.gpu),'--result',str(result)]
                    start = time.monotonic()
                    with (output/(case+'.log')).open('w') as log:
                        proc = subprocess.run(cmd, env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                    data = json.loads(result.read_text()) if result.is_file() else {}
                    metrics = data.get('metrics', {})
                    losses = metrics.get('loss_history', [])
                    ok = (proc.returncode == 0 and data.get('weights_changed') is True
                          and metrics.get('status') == 'completed' and bool(losses)
                          and all(math.isfinite(x) for x in losses))
                    report['cases'].append(dict(name=case, passed=ok, seconds=round(time.monotonic()-start,2),
                                                steps=metrics.get('current_step'), last_loss=losses[-1] if ok else None))
                    pending.write_text(json.dumps({**report, 'status':'running'},indent=2))
                    print('PASS' if ok else 'FAIL', case, flush=True)
    failed = any(not row['passed'] for row in report['cases'])
    pending.write_text(json.dumps({**report, 'status':'failed' if failed else 'passed'},indent=2))
    return int(failed)


if __name__ == '__main__':
    sys.exit(main())
