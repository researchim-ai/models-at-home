"""Run processor-only VLM checks in the selected GPU environment."""
import contextlib
import json
from pathlib import Path
import sys

# Direct script launches put services/ before the Hugging Face datasets package.
if __name__ == '__main__' and sys.path and Path(sys.path[0]).resolve() == Path(__file__).resolve().parent:
    sys.path.pop(0)

sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

if __name__ == '__main__':
    config = json.load(sys.stdin)
    with contextlib.redirect_stdout(sys.stderr):
        from backend.services.accelerators.runtime import prepare_worker
        prepare_worker(config)
        from backend.services.vlm_preflight import inspect
        result = inspect(config)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
