"""Generate executable notebooks from trusted, explicitly listed Studio sources."""
import hashlib
from importlib.metadata import PackageNotFoundError, version
import pprint
import json
import re
from typing import Literal

from backend.services.posttraining import objective

from .runtime import CHECK, DRIVER, IMPORTS, REWARD_CHECK, RUN, SETUP
from .bundle import sources
from .validation import validate


def build(kind: Literal['llm', 'vlm', 'vla'], raw: dict):
    cfg, params = validate(kind, raw)
    files, visible = sources(kind, cfg)
    stage = cfg['stage']
    policy = objective(cfg['grpo_algorithm']) if stage in ('grpo', 'vlm_grpo') else None
    title = f"{kind.upper()} · {stage}" + (f" · {policy.label}" if policy else '')
    if re.search(r'(?i)"(?:api_key|access_token|password|hf_token|secret|authorization)"\s*:|hf_[A-Za-z0-9]{20,}|://[^/\s"]+@', json.dumps(params)):
        raise ValueError('Remove credentials from settings before exporting')
    files['driver.py'] = DRIVER.format(imports=IMPORTS[kind], check=CHECK if kind != 'llm' else
        'settings = request.model_dump()\nnormalize(settings)\nprint("Configuration validated:", settings["stage"])')
    visible.append('driver.py')
    cells = []

    def cell(source, markdown=False, hidden=False):
        entry = dict(cell_type='markdown' if markdown else 'code', id=f'step-{len(cells)}',
                     metadata={'jupyter': {'source_hidden': True}} if hidden else {}, source=source)
        if not markdown:
            entry.update(outputs=[], execution_count=None)
        cells.append(entry)

    cell(f'# Models at Home · {title}\n\n'
         'Используйте ядро Python из окружения Studio с установленными ML-зависимостями. '
         'Сервер Studio не нужен. Модули обучения включены ниже. Веса, датасеты и чекпойнты остаются на диске. '
         'Проверьте пути и GPU, особенно при переносе. Перед публикацией удалите личные пути. '
         'Для обычной проверки выполните все ячейки. Обучение включается отдельно в конце.', True)
    packages = ['torch', 'transformers', 'accelerate', 'peft', 'datasets', 'fastapi', 'pydantic']
    if cfg.get('training_backend') == 'unsloth':
        packages += ['unsloth', 'unsloth-zoo']
    if cfg.get('architecture') in ('act', 'smolvla', 'pi0'):
        packages += ['lerobot']
    versions = {}
    for package in packages:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            pass
    cell(SETUP + '\n# Versions recorded at export time, not an installer.\n' +
         'export_versions = ' + pprint.pformat(versions) + '\nprint(export_versions)')
    cell('## 1. Настройки эксперимента\nИзменяйте поля config перед проверкой. '
         'Относительный output_dir создаётся в новой рабочей папке запуска.', True)
    cell('config = ' + pprint.pformat(params, sort_dicts=False, width=100))
    cell('## 2. Реализация\nКаждая ячейка %%studio_source сохраняет исходник модуля в памяти. '
         'После правки выполните эту ячейку повторно. При запуске Python импортирует именно эти версии.\n\n' +
         (policy.description_ru + ' Группа ответов → награды → преимущества → градиент политики. '
          'Смотрите также _collect, _update_once и train.' if policy else
          'Проследите путь от подготовки батча до вычисления loss, шага оптимизатора и сохранения весов.'), True)
    counts = {}

    def module(name, hidden):
        source = files[name]
        if not name.endswith('.py') or not source.strip():
            cell(f'files[{name!r}] = {{0: {source!r}}}', hidden=True)
            counts[name] = 1
            return
        parts = []
        while len(source) > 80000:
            cut = source.rfind('\n', 0, 80000) + 1
            if not cut:
                raise ValueError(f'Source line exceeds notebook limit: {name}')
            parts.append(source[:cut])
            source = source[cut:]
        parts.append(source)
        counts[name] = len(parts)
        for index, part in enumerate(parts):
            cell(f'%%studio_source {name} {index}\n' + part, hidden=hidden)

    if policy and cfg.get('llm_grpo_worker_version') != 0:
        cell('### Проверка сигнала награды\n' + policy.example_ru, True)
        cell('rewards = [0.0, 1.0, 1.0, 3.0]')
        files['driver.py'] += REWARD_CHECK
    for name in visible:
        cell('### ' + name, True)
        module(name, False)
    cell('## 3. Вспомогательные модули\nСнимок зависимостей проекта. Выполните и свёрнутые ячейки.', True)
    for name in sorted(files.keys() - set(visible)):
        module(name, True)
    cell('## 4. Проверка\nДля LLM проверяются настройки и пути. VLM и VLA также выполняют preflight. '
         'Проверка не гарантирует, что обучение поместится в память.', True)
    example = ', rewards' if policy and cfg.get('llm_grpo_worker_version') != 0 else ''
    cell('expected = ' + repr(counts) + '\n' + RUN + f'checked = pipeline("check"{example})')
    cell('## 5. Обучение\nПоменяйте False на True и выполните ячейку один раз. '
         'Следите за шагами и loss. Путь к результатам печатается при запуске.', True)
    cell('START_TRAINING = False\nif START_TRAINING:\n    result = pipeline("train")')
    notebook = dict(nbformat=4, nbformat_minor=5, cells=cells, metadata={
        'kernelspec': {'name':'python3', 'display_name':'Python 3', 'language':'python'},
        'studio': {'title':title, 'section':'Pipelines', 'kind':kind, 'stage':stage, 'objective':policy.id if policy else None,
                   'sha256':{k:hashlib.sha256(v.encode()).hexdigest() for k,v in files.items()}}})
    return notebook
