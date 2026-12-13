"""Run dependency discovery in the selected isolated Python, without ML imports."""
import contextlib
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from backend.services.environments.research_runtime import probe
try:
    config=json.loads(sys.stdin.read(64001))
    with contextlib.redirect_stdout(sys.stderr):
        result=probe(config)
    print(json.dumps(result, allow_nan=False))
except Exception as error:
    print(json.dumps({'error':str(error)}))
    sys.exit(1)
