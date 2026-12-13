"""Bootstrap bundled ML code without treating the data workspace as its location."""
import sys
from backend.paths import bundled_runtime_root

_runtime = bundled_runtime_root()
if _runtime is not None and str(_runtime) not in sys.path:
    sys.path.insert(0, str(_runtime))
