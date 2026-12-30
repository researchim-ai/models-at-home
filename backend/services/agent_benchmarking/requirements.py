"""Offline checks for pinned agent SDKs, source trees and selected tasks."""
from importlib import metadata, util
from pathlib import Path
import subprocess

from .terminal_index import RESOURCES

PACKAGES = {
    'terminal_bench_41': [('harbor', 'harbor', '0.27.0')],
    'swe_pro_v2': [('harbor', 'harbor', '0.27.0'), ('mini-swe-agent', 'minisweagent', '2.4.6')],
    'arc_agi_3': [('arc-agi', 'arc_agi', '0.9.10')],
    'tau_bench_20': [('tau2', 'tau2', '2.0.0+mah.1')],
}
SOURCE_FILES = {
    'swe': ('v2/tasks', 'v2/hard51_ids.txt', 'v2/tooling/host_mini_swe.py',
            'v2/tooling/patch_replay.py', 'v2/tooling/configs/mini_toolcall.yaml'),
    'tau': ('data/tau2',),
}


def package_issues(identifier):
    issues = []
    for package, module, expected in PACKAGES[identifier]:
        try:
            actual = metadata.version(package)
        except metadata.PackageNotFoundError:
            actual = None
        if actual != expected or util.find_spec(module) is None:
            issues.append(f"{package}=={expected} required (found {actual or 'no distribution'})")
    return issues


def revision(path: Path):
    if not (path / '.git').is_dir():
        return None
    proc = subprocess.run(['git', '-C', str(path), 'rev-parse', '--verify', 'HEAD'],
                          capture_output=True, text=True, timeout=5)
    return proc.stdout.strip() if proc.returncode == 0 else None


def source_issues(path, kind, expected):
    try:
        if revision(path) != expected:
            return [f'{kind} source checkout required at {expected[:12]}']
    except (OSError, subprocess.TimeoutExpired) as exc:
        return [f'Cannot check {kind} checkout: {exc}']
    return [f'Missing {kind}/{name}' for name in SOURCE_FILES[kind] if not (path / name).exists()]


def terminal_ids(config):
    requested = set(config['task_ids'])
    unknown = requested.difference(RESOURCES)
    if unknown:
        raise ValueError('Unknown Terminal-Bench task IDs: ' + ', '.join(sorted(unknown)[:5]))
    return [name for name in RESOURCES if not requested or name in requested][:config['limit']]


def terminal_checks(config, free):
    ids = terminal_ids(config)
    resources = [RESOURCES[name] for name in ids]
    cpus, ram, disk, gpus = (max(column) for column in list(zip(*resources))[:4])
    yield {'name': 'Terminal-Bench · Docker limits',
           'ready': config['cpus'] >= cpus and config['memory_gib'] * 1024 >= ram,
           'detail': f'{len(ids)} tasks · peak {cpus} CPU, {ram / 1024:g} GiB RAM'}
    yield {'name': 'Terminal-Bench · task storage', 'ready': free >= disk / 1024,
           'detail': f'{disk / 1024:g} GiB peak requested, {free:.1f} GiB free on workspace volume. Check Docker storage separately.'}
    if not gpus:
        return
    types = {kind for row in resources for kind in row[4]}
    detail = f"{gpus} × {', '.join(sorted(types))} · NVIDIA Container Toolkit"
    try:
        docker = subprocess.run(['docker', 'info', '--format', '{{json .Runtimes}}'],
                                capture_output=True, text=True, timeout=8, check=True)
        cards = subprocess.run(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'],
                               capture_output=True, text=True, timeout=8, check=True).stdout.splitlines()
        ready = 'nvidia' in docker.stdout.lower() and all(
            sum(any(kind.lower() in card.lower() for kind in kinds) if kinds else True
                for card in cards) >= count for _, _, _, count, kinds in resources if count)
        detail += ' · detected ' + (', '.join(cards) or 'none')
    except (OSError, subprocess.SubprocessError) as exc:
        ready = False
        detail += f' · {exc}'
    yield {'name': 'Terminal-Bench · GPU containers', 'ready': ready, 'detail': detail}


def subset(c):
    if c['benchmark'] == 'terminal_bench_41':
        return len(terminal_ids(c)) != len(RESOURCES)
    return (c['limit'] is not None or bool(c['task_ids']) or c['benchmark'] == 'arc_agi_3'
            or (c['benchmark'] == 'swe_pro_v2' and c['swe_subset'] == 'hard51')
            or (c['benchmark'] == 'tau_bench_20' and (c['tau_domain'] != 'all' or c['language'] != 'all')))
