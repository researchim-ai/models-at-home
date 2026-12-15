"""Manage trusted scalar reward modules in a Studio checkout."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from backend.services.posttraining.scaffold import publish, validate_extension
from .registry import BUILTINS, ENABLED, EXTENSIONS, RULES

ROOT = Path(__file__).resolve().parents[3]
PACKAGE = Path('backend/services/rewards')
MODULE = '''"""Replace the starter comparison and update its tests before training."""
ID = {name!r}
LABEL = {label!r}
VERSION = 1


def score(answer: str, reference: str) -> float:
    return float(bool(reference.strip()) and answer.strip().casefold() == reference.strip().casefold())
'''
TEST = '''from backend.services.rewards.recipe import Recipe, evaluate_recipe


def test_{name}_reward():
    recipe = Recipe(terms=[dict(id={name!r}, weight=.5)])
    for kind in ('llm', 'vlm'):
        assert evaluate_recipe(kind, recipe, ' Red ', 'red')['total'] == .5
        assert evaluate_recipe(kind, recipe, 'blue', 'red')['total'] == 0
        assert evaluate_recipe(kind, recipe, '', 'red')['total'] == 0
'''


def scaffold(root, name, label):
    reserved = RULES.union(ENABLED, EXTENSIONS, *BUILTINS.values())
    validate_extension(name, label, reserved)
    files = {
        root / PACKAGE / f'{name}.py': MODULE.format(name=name, label=label),
        root / 'backend/tests' / f'test_reward_{name}.py': TEST.format(name=name),
    }
    return publish(root, root / PACKAGE / 'registry.py', name, files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    listing = commands.add_parser('list')
    listing.add_argument('--json', action='store_true')
    new = commands.add_parser('new')
    new.add_argument('name')
    new.add_argument('--label')
    commands.add_parser('check').add_argument('name', choices=sorted(EXTENSIONS))
    args = parser.parse_args()
    if args.command == 'list':
        rows = [dict(id=key, module=mod.__name__, version=mod.VERSION, label=mod.LABEL)
                for key, mod in EXTENSIONS.items()]
        print(json.dumps(rows, ensure_ascii=False) if args.json else
              '\n'.join(f"{r['id']}  {r['label']}  v{r['version']}" for r in rows))
    elif args.command == 'new':
        try:
            print(*scaffold(ROOT, args.name, args.label or args.name.replace('_', ' ').title()), sep='\n')
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
    else:
        test = ROOT / 'backend/tests' / f'test_reward_{args.name}.py'
        if not test.exists() and args.name != 'token_f1':
            parser.error(f'Missing {test.name}')
        files = ['backend/tests/test_reward_lab.py', 'backend/tests/test_pipeline_export.py']
        if test.exists():
            files.append(str(test))
        return subprocess.call([sys.executable, '-m', 'pytest', '-q', *files], cwd=ROOT)


if __name__ == '__main__':
    sys.exit(main())
