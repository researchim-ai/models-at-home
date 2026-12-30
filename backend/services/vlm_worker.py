"""Studio VLM entrypoint, keeping the external ML source tree unchanged."""
import argparse
import json
import sys
from pathlib import Path

# Direct script launches put services/ before the Hugging Face datasets package.
if __name__ == '__main__' and sys.path and Path(sys.path[0]).resolve() == Path(__file__).resolve().parent:
    sys.path.pop(0)

sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--metrics', required=True)
    args = parser.parse_args()
    try:
        from backend.services.vlm_runtime import configure
        config = json.loads(Path(args.config).read_text())
        if config.get('architecture') == 'blueprint_vlm':
            from backend.services.blueprint_vlm import train
            from homellm.training.vlm_common import MetricsLogger
            train(config, MetricsLogger(Path(args.metrics)))
            return
        from backend.services.accelerators.runtime import prepare_worker
        prepare_worker(config)
        configure(config)
        if config.get('deterministic_training'):
            import torch
            torch.use_deterministic_algorithms(True)
            torch.backends.cudnn.benchmark = False
        if config['stage'] != 'vlm_grpo':
            from accelerate.utils import set_seed
            set_seed(int(config.get('seed', 42)))
        from homellm.training.vlm_common import MetricsLogger
        from importlib import import_module
        from backend.services.pipelines.stages import stage_for
        stage = stage_for('vlm', config['stage'])
        run = getattr(import_module(stage.implementation), stage.entrypoint)
        run(config, MetricsLogger(Path(args.metrics)))
    except Exception as exc:
        import traceback
        from backend.paths import atomic_json
        path = Path(args.metrics)
        try:
            previous = json.loads(path.read_text())
        except (OSError, ValueError):
            previous = {}
        atomic_json(path, {**previous, 'status': 'error', 'error': str(exc) + '\n' + traceback.format_exc()})
        raise



if __name__ == '__main__':
    main()
