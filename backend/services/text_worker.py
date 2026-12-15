"""Studio compatibility layer for the installed text training runtime."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Direct script launches put services/ before the Hugging Face datasets package.
if __name__ == '__main__' and sys.path and Path(sys.path[0]).resolve() == Path(__file__).resolve().parent:
    sys.path.pop(0)

# The worker runs with the ML workspace as cwd, including packaged installs.
sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


from backend.services.models.text_adapter import configure


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--metrics', required=True)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    if config.get('training_backend') == 'unsloth':
        # Import before Transformers; never silently substitute another backend.
        from homellm.training.unsloth_sft import is_unsloth_available, run_unsloth_sft
        if not is_unsloth_available():
            raise RuntimeError('Unsloth was selected but is not installed in this Python environment')
        from homellm.app.trainer_worker import MetricsLogger
        run_unsloth_sft(config, MetricsLogger(Path(args.metrics)))
        return
    from homellm.app import trainer_worker
    configure(trainer_worker, config)
    trainer_worker.run_training(config, Path(args.metrics))


if __name__ == '__main__':
    main()
