"""Code executed by the exported notebook, independent of the Studio server."""
SETUP = '''from pathlib import Path
import json, os, sys, tempfile, subprocess
from IPython.core.magic import register_cell_magic

files = {}
@register_cell_magic
def studio_source(filename, cell):
    # Store editable modules without importing Torch before Unsloth.
    name, number = filename.rsplit(' ', 1)
    files.setdefault(name, {})[int(number)] = cell
print(sys.executable)
'''

# Run in a fresh Python process so each worker sees exactly the edited sources.
DRIVER = '''from pathlib import Path
import json, sys, time
from backend.services import processes
import atexit
atexit.register(processes.shutdown)
params = json.loads(Path("settings.json").read_text(encoding="utf-8"))
{imports}
request = Schema.model_validate(params)
{check}
if sys.argv[1] == "train":
    result = start(request)
    run = Path("models-at-home/.runs") / result["run_id"]
    print("Run:", run.resolve(), flush=True)
    print("Output:", json.loads((run / "config.json").read_text())["output_dir"], flush=True)
    last = None
    try:
        while processes.is_running(run):
            metrics = json.loads((run / "metrics.json").read_text())
            state = (metrics.get("status"), metrics.get("step", metrics.get("current_step")), metrics.get("loss", (metrics.get("loss_history") or [None])[-1]))
            if state != last:
                print(*state, flush=True)
                last = state
            time.sleep(1)
    except KeyboardInterrupt:
        processes.stop(run)
        raise
    metrics = json.loads((run / "metrics.json").read_text())
    print({{k:v for k,v in metrics.items() if not isinstance(v, (list, dict))}})
    if metrics.get("status") != "completed":
        raise RuntimeError((run / "stderr.log").read_text(errors="replace")[-2000:] or str(metrics))
'''
CHECK = '''report = preflight(request)
for item in report["checks"]:
    print(item["name"], item["status"], item["detail"])
if not report["ready"]:
    raise ValueError("Preflight failed")'''
IMPORTS = {
    'llm': 'from backend.routes.training import TrainingRequest as Schema, start_training as start, _normalize_and_validate_training_config as normalize',
    'vlm': 'from backend.routes.vlm import VLMTrainingRequest as Schema, start_vlm_training as start, preflight_vlm as preflight',
    'vla': 'from backend.routes.vla import VLATrainingRequest as Schema, start, preflight',
}

RUN = '''def pipeline(mode, reward_example=None):
    if mode not in ("check", "train"):
        raise ValueError(mode)
    if set(files) != set(expected):
        raise ValueError("Run all source cells first: " + str(set(expected).symmetric_difference(files)))
    for name, count in expected.items():
        if set(files[name]) != set(range(count)):
            raise ValueError("Missing or extra source cells: " + name)
    root = Path(tempfile.mkdtemp(prefix="mah-", dir=Path.cwd())).resolve()
    print("Workspace:", root)
    for name, parts in files.items():
        source = ''.join(parts[i] for i in range(expected[name]))
        if name.endswith('.py'):
            compile(source, name, 'exec')
        path = (root / name).resolve()
        if not path.is_relative_to(root):
            raise ValueError(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
    (root / "settings.json").write_text(json.dumps(config, allow_nan=False), encoding="utf-8")
    if reward_example is not None:
        (root / "rewards.json").write_text(json.dumps(reward_example, allow_nan=False))
    env = {k:v for k,v in os.environ.items() if not k.startswith("MAH_")}
    env["MODELS_AT_HOME_ROOT"] = str(root / "models-at-home")
    env["PYTHONPATH"] = os.pathsep.join([str(root), env["MODELS_AT_HOME_ROOT"]])
    # The driver repeats validation on every launch, even after edits.
    with subprocess.Popen([sys.executable, "-u", "driver.py", mode], cwd=root,
                          env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, errors="replace") as proc:
        try:
            for line in proc.stdout:
                print(line, end="")
            if proc.wait():
                raise RuntimeError("Pipeline failed. See the report above.")
        except KeyboardInterrupt:
            import signal
            if os.name == "posix":
                proc.send_signal(signal.SIGINT)
            else:
                import psutil
                for child in reversed(psutil.Process(proc.pid).children(recursive=True)):
                    try:
                        child.terminate()
                    except psutil.NoSuchProcess:
                        pass
                proc.terminate()
            raise
    return root

'''


REWARD_CHECK = '''
if sys.argv[1] == "check":
    import torch
    from backend.services.posttraining import objective
    from backend.services.trainers.policy import native_config
    config = request.model_dump()
    policy = objective(config["grpo_algorithm"])
    scores = torch.tensor(json.loads(Path("rewards.json").read_text()), dtype=torch.float32)
    print("Advantages:", policy.advantages(scores, native_config(config)).tolist())
'''
