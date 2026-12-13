import contextlib
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from backend.services.environments.providers import report
with contextlib.redirect_stdout(sys.stderr):result=report()
print(json.dumps(result))
