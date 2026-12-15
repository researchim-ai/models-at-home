"""Developer tools for trusted, repository-local policy extensions."""
import argparse
import json
from pathlib import Path
from .scaffold import publish, validate_extension
import subprocess
import sys

from . import REGISTRY, catalog, objective_module
from .algorithms import ENABLED

ROOT = Path(__file__).resolve().parents[3]
PACKAGE = Path('backend/services/posttraining/algorithms')

MODULE = '''"""Starter objective. Replace the example and its tests before publishing."""
from ..contract import Guide, Objective


def advantages(rewards, rl):
    centered = rewards - rewards.mean(dim=-1, keepdim=True)
    return centered.clamp(-1.0, 1.0)


POLICY = Objective(
    id={name!r},
    label={label!r},
    description='Example. Clip centered rewards to [-1, 1].',
    description_ru='Пример. Ограничивает отклонения от среднего диапазоном от −1 до 1.',
    base='grpo',
    advantage=advantages,
    version=1,
    example_ru='Для [0, 1, 1, 3] ожидайте [−1, −0.25, −0.25, 1].',
    guide=Guide(
        formula='A = clip(r − mean(r), −1, 1)',
        use=('Example of clipping centered scores.', 'Учебный пример ограничения наград.'),
        experiment=('Multiply one score by ten.', 'Увеличьте одну награду в десять раз.'),
        diagnostic=('Check saturation at ±1.', 'Проверьте насыщение при ±1.'),
    ),
)
'''

TEST = '''"""Numerical examples for the {name} policy."""
import torch

from backend.services.posttraining import objective


def test_{name}_advantages():
    policy = objective({name!r})
    scores = torch.tensor([0., 1., 1., 3.], requires_grad=True)
    actual = policy.advantages(scores, None)
    torch.testing.assert_close(actual, torch.tensor([-1., -.25, -.25, 1.]))
    assert not actual.requires_grad
    torch.testing.assert_close(policy.advantages(torch.ones(4), None), torch.zeros(4))
'''


def scaffold(root, name, label):
    validate_extension(name, label, set(REGISTRY) | set(ENABLED))
    manifest = root / PACKAGE / '__init__.py'
    files = {
        root / PACKAGE / f'{name}.py': MODULE.format(name=name, label=label),
        root / 'backend/tests' / f'test_objective_{name}.py': TEST.format(name=name),
    }
    return publish(root, manifest, name, files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    listing = commands.add_parser('list', help='Show registered algorithms and source locations')
    listing.add_argument('--json', action='store_true')
    new = commands.add_parser('new', help='Create and register a starter module and its numerical test')
    new.add_argument('name')
    new.add_argument('--label')
    check = commands.add_parser('check', help='Run CPU checks for one algorithm or the whole catalog')
    check.add_argument('name', nargs='?', choices=tuple(REGISTRY))
    args = parser.parse_args()
    if args.command == 'list':
        rows = [dict(row, module=objective_module(row['id'])) for row in catalog()]
        if args.json:
            print(json.dumps(rows, ensure_ascii=False, indent=2))
        else:
            for row in rows:
                print(row['id'], row['label'], f"v{row['version']}", row['module'], sep='\t')
    elif args.command == 'new':
        try:
            paths = scaffold(ROOT, args.name, args.label if args.label is not None else args.name.replace('_', ' ').title())
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        print(*paths, sep='\n')
        print(f'Next: python -m backend.services.posttraining check {args.name}')
    else:
        tests = 'backend/tests/test_modular_training.py'
        targets = [tests]
        if args.name:
            targets = [f'{tests}::test_discovery_does_not_initialize_training_frameworks',
                       f'{tests}::test_policy_execution[{args.name}]',
                       *(f'{tests}::test_advertised_algorithm_is_editable_in_both_notebooks[{args.name}-{pair}]'
                         for pair in ('llm-grpo', 'vlm-vlm_grpo'))]
        for name in ([args.name] if args.name else REGISTRY):
            path = Path('backend/tests') / f'test_objective_{name}.py'
            if (ROOT / path).is_file():
                targets.append(str(path))
        return subprocess.call([sys.executable, '-m', 'pytest', '-q', *targets], cwd=ROOT)


if __name__ == '__main__':
    sys.exit(main())
