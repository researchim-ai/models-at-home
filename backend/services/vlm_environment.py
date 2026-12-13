"""VLM workers use the same installed packages as the Studio backend."""
from backend.services.runtime_environment import python_command as runtime_python


def python_command():
    return runtime_python('MAH_VLM_PYTHON')
