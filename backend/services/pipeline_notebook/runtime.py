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

MODEL_INPUTS = '''_verified = {}
def resolve_models(settings):
    import hashlib
    for key, snapshot in snapshots.items():
        path=Path(settings[key]).expanduser()
        if not path.is_dir() or any(not (path / name).is_file() for name in snapshot['files']):
            from huggingface_hub import snapshot_download
            print('Resolving',snapshot['repo'], snapshot['revision'])
            path=Path(snapshot_download(snapshot['repo'],revision=snapshot['revision'],
                       allow_patterns=list(snapshot['files']),local_files_only=not FETCH_MODELS))
            settings[key]=str(path)
        for name, info in snapshot['files'].items():
            file=path/name
            stat=file.stat()
            changed=stat.st_size!=info['bytes']
            if REQUIRE_MATCH and not changed and info['sha256']:
                signature=(file,stat.st_size,stat.st_mtime_ns)
                if signature not in _verified:
                    with file.open('rb') as stream:
                        _verified[signature]=hashlib.file_digest(stream,'sha256').hexdigest()
                changed=_verified[signature]!=info['sha256']
            if changed:
                if REQUIRE_MATCH:
                    raise ValueError('Different model file: '+str(file))
                print('Model file size changed:',file)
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
    if metrics.get('policy_stats', {{}}).get('history'):
        print('Best weights:', metrics['policy_stats'].get('best_path'))
        print('Validation:', metrics['policy_stats']['history'][-1])
    transfer = metrics.get('policy_stats', {{}}).get('transfer')
    if transfer:
        print(transfer['version'], 'step', transfer['step'])
        for task in sorted(set(p['task'] for p in transfer['pairs'])):
            pairs = [p for p in transfer['pairs'] if p['task'] == task]
            print(task, 'before', sum(p['before']['passed'] for p in pairs),
                  'after', sum(p['after']['passed'] for p in pairs), 'of', len(pairs))
    if metrics.get('online_evaluation'):
        print('Simulator evaluation:', metrics['online_evaluation'])
    for key in ('policy_autotune','policy_correction'):
        if metrics.get(key):
            print(key, metrics[key])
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
    'world': 'from backend.routes.world_models import WorldRequest as Schema, start, preflight',
    'llm': 'from backend.routes.training import TrainingRequest as Schema, start_training as start, _normalize_and_validate_training_config as normalize',
    'vlm': 'from backend.routes.vlm import VLMTrainingRequest as Schema, start_vlm_training as start, preflight_vlm as preflight',
    'vla': 'from backend.routes.vla import VLATrainingRequest as Schema, start, preflight',
}

RUN = '''def pipeline(mode, reward_example=None, *, gpu_override=None):
    if mode not in ("check", "train"):
        raise ValueError(mode)
    if set(files) != set(expected):
        raise ValueError("Run all source cells first: " + str(set(expected).symmetric_difference(files)))
    for name, count in expected.items():
        if set(files[name]) != set(range(count)):
            raise ValueError("Missing or extra source cells: " + name)
    import hashlib, base64
    def verify(ok, label):
        if not ok:
            if REQUIRE_MATCH:
                raise ValueError('Replay mismatch: '+label)
            print('Modified since export:', label)
    verify(hashlib.sha256(json.dumps(config, sort_keys=True, allow_nan=False).encode()).hexdigest()==config_sha, 'config')
    root = Path(tempfile.mkdtemp(prefix="mah-", dir=Path.cwd())).resolve()
    print("Workspace:", root)
    (root / "models-at-home").mkdir()
    settings = dict(config)
    if gpu_override is not None:
        if type(gpu_override) is not int or gpu_override < 0 or 'stages' not in settings:
            raise ValueError("WORKFLOW_GPU must be None or a nonnegative GPU index.")
        settings['stages'] = {name: dict(stage, gpu_ids=[gpu_override])
                              for name, stage in settings['stages'].items()}
        print("Using GPU", gpu_override, "for all stages. Verify available memory on this device.")
    resolve_models(settings)
    for name, parts in files.items():
        source = ''.join(parts[i] for i in range(expected[name]))
        if name in blank_lines:
            lines = source.split('\\n')
            for i,indent in blank_lines[name].items():
                if i < len(lines) and not lines[i]:
                    lines[i]=indent
            source='\\n'.join(lines)
        # IPython may append a final newline to the source magic.
        verify(hashlib.sha256(source.rstrip('\\n').encode()).hexdigest()==source_sha[name], name)
        if name.endswith('.py'):
            compile(source, name, 'exec')
        path = (root / name).resolve()
        if not path.is_relative_to(root):
            raise ValueError(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        if name == 'embedded.json':
            for relative,encoded in json.loads(source).items():
                target=(root/relative).resolve()
                if not target.is_relative_to(root/'inputs'):
                    raise ValueError('Unsafe embedded path')
                target.parent.mkdir(parents=True,exist_ok=True)
                target.write_bytes(base64.b64decode(encoded, validate=True))
        elif name.endswith('.b64'):
            path.with_suffix('').write_bytes(base64.b64decode(source, validate=True))
        else:
            path.write_text(source, encoding="utf-8")
    for key, info in inputs.items():
        if info.get('file') and settings.get(key)==info["file"]:
            settings[key]=str(root / info["file"])
        if info.get("sha256"):
            with Path(settings[key]).open("rb") as stream:
                verify(hashlib.file_digest(stream, "sha256").hexdigest()==info["sha256"], key)
    (root / "settings.json").write_text(json.dumps(settings, allow_nan=False), encoding="utf-8")
    (root / "environment.json").write_text(json.dumps(studio_environment, indent=2), encoding="utf-8")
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
    rl = native_config(config)
    advantages = policy.advantages(scores, rl)
    print("Advantages:", advantages.tolist())
    if policy.id == "ngu":
        from backend.services.posttraining.algorithms.ngu import anchored_advantages
        expired = 4
        success = scores >= rl.ngu_threshold
        if not success.any() or success.all():
            print("No mixed group. Check the threshold.")
        else:
            advantages = anchored_advantages(success, len(scores) + expired)
            print("With expired failures:", advantages.tolist(), "Sum:", advantages.sum().item())
    if policy.id in ("gspo", "sapo", "ngu"):
        from types import SimpleNamespace
        # Identical ratios for each answer isolate the effect of the advantage.
        ratios = torch.tensor([2.0, 0.5]).expand(scores.numel(), -1)
        old = torch.full_like(ratios, -3.0)
        logps = (old + ratios.log()).requires_grad_()
        batch = SimpleNamespace(action_log_probs=old, log_probs_ref=logps.detach(),
                                advantages=advantages[:, None], action_mask=torch.ones_like(old))
        loss, _ = policy.loss(None, rl)(logps, batch)
        loss.backward()
        print("Example loss:", loss.item(), "Gradients by response:", logps.grad.tolist())
'''

PREFERENCE_CHECK = '''
if sys.argv[1] == "check":
    from types import SimpleNamespace
    import torch
    from backend.services.posttraining import objective
    from backend.services.trainers.policy import native_config
    config = request.model_dump()
    policy = objective(config["grpo_algorithm"])
    example = json.loads(Path("rewards.json").read_text())
    current = torch.tensor(example["student"], dtype=torch.float32, requires_grad=True)
    mask = torch.tensor(example["mask"], dtype=torch.bool)
    reference = torch.tensor(example["reference"]) if policy.needs_reference else None
    batch = SimpleNamespace(action_mask=mask, log_probs_ref=reference)
    loss, stats = policy.loss(None, native_config(config))(current, batch)
    loss.backward()
    print("Loss:", loss.item(), "Metrics:", {k: v.item() for k, v in stats.items()})
    print("Gradients by response:", current.grad.tolist())
    assert torch.isfinite(loss) and torch.isfinite(current.grad).all()
    assert not current.grad[~mask].any()
'''

INSPECT = '''def inspect_update(result, step=None):
    """Read an existing update without importing a model or modifying the checkpoint."""
    paths = result.glob("models-at-home/.runs/*/policy_steps/*.json")
    updates = {int(p.stem): p for p in paths if p.stem.isdecimal() and not p.is_symlink()}
    if not updates:
        print("No recorded updates")
        return None
    step = max(updates) if step is None else step
    if step not in updates:
        raise ValueError(f"Available steps: {sorted(updates)}")
    record = json.loads(updates[step].read_text(encoding="utf-8"))
    print(f"Step {step} · {record['algorithm']} · {record['tokens']} action tokens")
    print("Group    Policy   Reward    Advantage    Weighted loss")
    for row in record["rows"]:
        print(f"{row['group']:>5} {str(row['version']):>9} {row['reward']:>9.4f} "
              f"{row['advantage']:>12.4f} {row['loss']:>16.5f}")
    return record
'''
