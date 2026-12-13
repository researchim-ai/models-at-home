"""Text and Unsloth workers share the Studio interpreter."""
from backend.services.runtime_environment import python_command as runtime_python


def python_command(config):
    return runtime_python('MAH_LLM_PYTHON')
