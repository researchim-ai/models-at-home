"""Run outside the API process, including the disposable preflight update."""
import json
from pathlib import Path
import sys
import traceback

from backend.paths import atomic_json

if __name__ == '__main__':
    directory = Path(sys.argv[1])
    probe = '--probe' in sys.argv
    path = directory / 'metrics.json'
    try:
        from backend.services.jepa.runtime import train
        from backend.services.jepa.model import build
        config = json.loads((directory / 'config.json').read_text())
        if '--evaluate' in sys.argv:
            from backend.services.jepa.evaluation import evaluate
            evaluate(config, directory, lambda m: atomic_json(path, m))
            sys.exit(0)
        result = train(config, build, directory, None if probe else lambda m: atomic_json(path, m), probe)
        if probe:
            atomic_json(path, result)
    except Exception as exc:
        atomic_json(path, dict(status='error', error=str(exc)))
        traceback.print_exc()
        sys.exit(1)
