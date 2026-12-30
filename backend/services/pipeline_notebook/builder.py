"""Generate executable notebooks from trusted, explicitly listed Studio sources."""
import hashlib
from importlib.metadata import PackageNotFoundError, version
import pprint
import json
import re
from typing import Literal

from backend.services.posttraining import objective

from .runtime import CHECK, DRIVER, IMPORTS, INSPECT, PREFERENCE_CHECK, REWARD_CHECK, RUN, SETUP
from .bundle import sources
from .validation import validate


def build(kind: Literal['llm', 'vlm', 'vla', 'diffusion', 'distillation', 'selection'], raw: dict):
    if kind in ('selection','distillation'):
        if kind == 'selection':
            from . import selection as pipeline
            from backend.services.selection.core import METHODS
        else:
            from . import distillation as pipeline
            from backend.services.distillation.objectives import METHODS
        cfg, params, files, visible = pipeline.prepare(raw)
        label, paper, lesson = METHODS[cfg['method']]
    elif kind == 'diffusion':
        from . import diffusion
        from backend.services.diffusion.catalog import model_info
        from backend.services.diffusion.guides import GUIDES
        cfg, params = diffusion.prepare(raw)
        files, visible = diffusion.sources()
        info = model_info(cfg['model_id'])
    else:
        cfg, params = validate(kind, raw)
        files, visible = sources(kind, cfg)
    stage = cfg['stage']
    policy = objective(cfg['grpo_algorithm']) if stage in ('grpo', 'vlm_grpo') else None
    title = f"{kind.upper()} · {stage}" + (f" · {policy.label}" if policy else '')
    if re.search(r'(?i)"(?:api_key|access_token|password|hf_token|secret|authorization)"\s*:|hf_[A-Za-z0-9]{20,}|://[^/\s"]+@', json.dumps(params)):
        raise ValueError('Remove credentials from settings before exporting')
    if kind in ('selection','distillation'):
        title = 'LLM · ' + label
        files['driver.py'] = pipeline.DRIVER
    elif kind == 'diffusion':
        title = 'Diffusion · ' + info['name']
        files['driver.py'] = diffusion.DRIVER
    else:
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

    offline = kind == 'vla' and cfg.get('offline_method', 'bc') != 'bc'
    if cfg.get('online_env'):
        title = 'VLA · BC → GRPO · ' + cfg['online_env']
    if offline:
        title = 'VLA · Offline RL · ' + cfg['offline_method'].upper()
    if cfg.get('peft_variant'):
        from backend.services.peft_methods import METHODS as adapter_methods
        title += ' · ' + adapter_methods[cfg['peft_variant']][0]
    cell(f'# Models at Home · {title}\n\n'
         'Используйте ядро Python из окружения Studio с установленными ML-зависимостями. '
         'Сервер Studio не нужен. Модули обучения включены ниже. Датасеты и внешние чекпойнты остаются на диске. '
         'Проверьте пути и GPU, особенно при переносе. Перед публикацией удалите личные пути. '
         'Для обычной проверки выполните все ячейки. Обучение включается отдельно в конце.', True)
    if cfg.get('vision_component'):
        ref = cfg['vision_component']
        mode = 'заморожен' if ref['frozen'] else 'обучается вместе с моделью'
        cell(f"### {ref['method']} · энкодер {mode}\n\n"
             "В ноутбук включена копия локальных весов JEPA. Учитывайте это при публикации. "
             "RGB-кадр приводится к 64×64 и диапазону [−1, 1]. Из сетки 8×8 признаков "
             "проекция собирает вход целевой модели. Проекция обучается в обоих режимах. "
             f"Перед запуском проверяется SHA-256 `{ref['sha256']}`.", True)
    if offline:
        from backend.services.vla_guides import GUIDES, OFFLINE
        method = cfg['offline_method']
        label, lesson = GUIDES[method]
        guide = lesson.localized('ru')
        cell(f'### [{label}](https://arxiv.org/abs/{OFFLINE[method][0]})\n\n' + guide['use']
             + '\n\n' + guide['formula'] + '\n\n' + guide['experiment'] + ' ' + guide['diagnostic']
             + '\n\nДля каждого перехода нужны reward и done. При done=false добавьте next_image и next_state. '
             'Терминальные переходы не используют прогноз будущей награды.', True)
    packages = ['torch', 'transformers', 'accelerate', 'peft', 'datasets', 'fastapi', 'pydantic', 'regex']
    if kind == 'diffusion':
        packages = ['torch','pydantic','pillow','numpy','safetensors']
        lesson = GUIDES[info['family']][1].localized('ru')
        cell(f"### [{info['name']}]({info['source']})\n\n" + '\n\n'.join(lesson.values()), True)
    if kind == 'selection':
        cell(f'### [{label}](https://arxiv.org/abs/{paper})\n\n' + '\n\n'.join(lesson.localized('ru').values())
             + '\n\nКаждая строка JSONL содержит prompt и reference. Для отбора без модели добавьте список candidates. '
               'В папке каждого раунда selected.jsonl содержит диалоги для SFT, trace.jsonl сохраняет все оценки.', True)
    elif kind == 'distillation':
        cell(f'### [{label}](https://arxiv.org/abs/{paper})\n\n' + '\n\n'.join(lesson.localized('ru').values())
             + '\n\nВ teacher и student укажите локальные папки с весами. Для Logit KD нужны prompt и response, для генерации достаточно prompt. Результат в out/final_model.', True)
    if cfg.get('peft_variant'):
        name, paper, guide = adapter_methods[cfg['peft_variant']]
        cell(f'### [{name}](https://arxiv.org/abs/{paper})\n\n' + '\n\n'.join(guide.localized('ru').values()), True)
    from backend.services.optimizer_methods import METHODS as optimizers
    if cfg.get('optimizer') in optimizers:
        name, url, guide = optimizers[cfg['optimizer']]
        cell(f'### [{name}]({url})\n\n' + '\n\n'.join(guide.localized('ru').values()), True)
    if cfg.get('online_env','').startswith('Fetch'):
        packages += ['gymnasium-robotics','mujoco']
    if cfg.get('policy_rollout_gpu') is not None:
        packages.append(cfg.get('policy_rollout_engine','vllm'))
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
    if policy:
        guide = policy.guide.localized('ru')
        link = f' · [arXiv {policy.paper}](https://arxiv.org/abs/{policy.paper})' if policy.paper else ''
        cell(f'### {policy.label} · v{policy.version}{link}\n\n' + guide['use']
             + '\n\n`' + guide['formula'] + '`\n\n**Эксперимент**\n\n' + guide['experiment']
             + '\n\n**Что проверить**\n\n' + guide['diagnostic'], True)
    if (cfg.get('grpo_reward_recipe') or {}).get('neural'):
        cell('### Neural RM\nСеть 68 → 16 → 1 добавляет к правилам оценку по символьным триграммам '
             'ответа и их совпадению с эталоном. Веса находятся в grpo_reward_recipe.neural. '
             'Проверяйте ранжирование на независимых парах до обучения политики.', True)
    if policy and cfg.get('val_data_path'):
        cell('### Проверка на отдельных данных\nВ val_data_path укажите отдельный JSONL. '
             'Студия использует первые policy_eval_limit задач и по одному ответу без сэмплирования. '
             'При eval_steps = 0 сравниваются начало и конец обучения. В остальных случаях '
             'проверка повторяется через указанное число шагов. Доля ответов выше порога зависит '
             'от функции награды и не всегда равна точности.', True)
    if cfg.get('online_env'):
        cell('### Online VLA · BC → GRPO\nПосле online_after шагов на демонстрациях политика пробует '
             'действия из одинаковых начальных состояний. Оценка группы включает сокращение расстояния до цели. '
             'В online_evaluation сохраняются только награда симулятора и успешность на отдельных стартах. '
             'Для Fetch установите gymnasium-robotics и mujoco.', True)
    if policy and cfg.get('policy_transfer_count'):
        cell('### Перенос навыка\nДо первого обновления и после последнего шага модель решает одни и те же '
             f"задачи без демонстраций, по {cfg['policy_transfer_count']} каждого типа. "
             'Проверяем поиск с расчётом, доступ по ключу и вычисление индекса. Важны порядок команд и точный ответ. '
             'Результаты не влияют на выбор весов и сохраняются в policy_stats.transfer.pairs.', True)
    if policy and cfg.get('policy_round_steps'):
        cell('### Автоматические раунды\nНа границе раунда выполняется проверка на исходной выборке. '
             'Затем генератор меняет тренировочные задачи и добавляет к приоритету половину '
             'сглаженной доли ошибок на обучении за предыдущий раунд. Веса и оптимизатор сохраняются.', True)
    if policy and cfg.get('policy_fade_demos'):
        cell('### Убираем примеры решения\nС каждым раундом растёт доля тренировочных задач без демонстрации. '
             'В последнем раунде модель видит только условие и наблюдения. Проверочная выборка не меняется.', True)
    if policy and cfg.get('policy_error_replay'):
        cell('### Повтор ошибок\nПосле раунда выбираем задания с наибольшей долей ошибок в последней группе. '
             'Сохраняем исходные параметры задачи, меняем формулировку и даём новую попытку. '
             'Ответы неудачных попыток и оценка на проверочных данных в обучение не попадают.', True)
    if policy and cfg.get('policy_curriculum'):
        cell('### Адаптивная выборка задач\nДля каждого task_name студия оценивает долю успешных ответов p '
             'с экспоненциальным сглаживанием. Приоритет равен 4p(1−p) + 1/(1+число выборов). '
             'Каждый четвёртый выбор после первого обхода сохраняет охват всех типов задач. '
             'Проверочные примеры не меняют приоритеты.', True)
    if policy and cfg.get('policy_deterministic'):
        cell('### Воспроизводимость\nВключён строгий режим PyTorch с SDPA и фиксированным батчем оценки. Запускайте с теми же весами, данными, '
             'версиями библиотек и GPU. Если для операции нет детерминированного варианта, обучение остановится. '
             'При восстановлении оставьте policy_deterministic включённым.', True)
    if policy and cfg.get('policy_auto_scoring') and not cfg.get('policy_deterministic'):
        cell('### Размер батча оценки\nНа CUDA калибруем по выделенной памяти, до четырёх ответов одной длины. '
             'После нехватки памяти лимит уменьшается. Размер батча обучения не меняется.',True)
    if policy and cfg.get('policy_rollout_gpu') is not None:
        cell('### Экспериментальная генерация\nТребуются Linux, выбранный движок (Transformers, vLLM или SGLang) и две GPU. Проверьте gpu_ids и '
             'policy_rollout_gpu. В collect_groups следующий запрос запускается до оценки текущего. '
             'Режимы corrected и async используют min(cap, exp(log π_train − log π_sampler)) для каждого токена. В async допускается отставание на один шаг. Для обычной генерации задайте '
             'policy_rollout_gpu = None в config.', True)
    if policy and kind == 'vlm' and cfg.get('policy_turns',1) > 1:
        cell('### Визуальные переходы\nВ строках с state_images путь к новому кадру задаётся для состояния ACT. '
             'Перенесите каталог изображений вместе с JSONL. При смене кадра его токены входят в контекст, '
             'но маскируются в loss. Для этого нужны сетка изображений и токены границ Qwen.', True)
    if policy and cfg.get('policy_turns', 1) > 1:
        cell('### ACT · среда с состоянием\nКоманда ACT выбирает переход из actions текущего состояния. '
             'Задайте environment с полями start, goal и states. Наблюдения хранятся в observation. '
             'До достижения цели награда равна нулю. На финальный ответ нужен отдельный ход.', True)
        cell('### LOOKUP\nПо умолчанию нужен словарь lookup. Поле policy_tools задаёт список разрешённых команд в строке. SEARCH возвращает до пяти ключей по подстроке. CALC вычисляет одну операцию (+ - * /) без словаря. Завершив ход командой '
             '`LOOKUP key`, модель видит значение и продолжает. Проверьте action_mask в interact. '
             'Нули исключают наблюдение из loss, единицы сохраняют запрос и финальный ответ.', True)
    if policy and (cfg.get('policy_token_budget') or cfg.get('policy_patience') or cfg.get('policy_save_best')):
        cell('### Бюджет и выбор весов\npolicy_token_budget учитывает токены модели в обучении, включая повторы. '
             'policy_patience задаёт число проверок без прироста выше policy_min_delta. '
             'policy_save_best сохраняет каждый новый максимум отдельно от final_model.', True)
    cell('## 2. Реализация\nКаждая ячейка %%studio_source сохраняет исходник модуля в памяти. '
         'После правки выполните эту ячейку повторно. При запуске Python импортирует именно эти версии.\n\n' +
         (policy.description_ru + ' В разделе ниже есть упражнение и исходный код функции потерь.'
          if policy and policy.mode != 'rollout' else policy.description_ru + ' Группа ответов → награды → преимущества → градиент политики. '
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
        if policy.mode == 'rollout':
            example = '' if policy.example_ru == guide['experiment'] else policy.example_ru
            cell('### Проверка сигнала награды\n' + example
                 + '\n\nПример формата JSONL\n\n```json\n' + json.dumps(policy.example_row(kind)) + '\n```', True)
            cell('rewards = ' + json.dumps(policy.example_rewards))
            files['driver.py'] += REWARD_CHECK
        else:
            teacher = policy.mode == 'teacher'
            row = policy.example_row(kind)
            cell(f'### {policy.label}\n\n'
                 + policy.example_ru + '\n\nПример одной строки JSONL\n\n```json\n'
                 + json.dumps(row) + '\n```\n\n'
                 + ('Одна строка соответствует ответу учителя.' if teacher else
                    'Первая строка — выбранный ответ, вторая — отклонённый. Δ измеряет преимущество первого.')
                 + ' В student записаны log p токенов ответа без промпта. Ноль в mask исключает заполнитель. '
                 + ('Reference содержит log p до обновления весов. ' if policy.needs_reference else '')
                 + 'Здесь softplus(x) = log(1 + exp(x)). В расчёте участвуют только токены с mask = 1. '
                 + 'Например, для первой строки сумма log p равна −1.2, среднее равно −0.6. '
                 + 'Измените первое число в student и повторите проверку. Отрицательный градиент означает, '
                 'что шаг спуска увеличивает соответствующий log p. У заполнителя градиент всегда нулевой.', True)
            demo = dict(student=[[-0.4, -0.8, 0.0], [-1.0, -0.9, -0.8]], mask=[[1, 1, 0], [1, 1, 1]])
            if teacher:
                demo = {k: rows[:1] for k, rows in demo.items()}
            if policy.needs_reference:
                demo['reference'] = [[-0.7, -0.9, 0.0], [-0.8, -0.8, -0.8]]
            cell('example = ' + pprint.pformat(demo))
            files['driver.py'] += PREFERENCE_CHECK
    for name in visible:
        cell('### ' + name, True)
        module(name, False)
    cell('## 3. Вспомогательные модули\nСнимок зависимостей проекта. Выполните и свёрнутые ячейки.', True)
    for name in sorted(files.keys() - set(visible)):
        module(name, True)
    if kind == 'selection':
        cell('## 4. Проверка\nПроверяем формат JSONL и настройки отбора без генерации.', True)
    elif kind == 'distillation':
        cell('## 4. Проверка\nСверяем токенизаторы, доступность устройства и длины примеров до загрузки весов.', True)
    elif kind == 'diffusion':
        cell('## 4. Проверка\nПроверяем устройство, формат обучающих данных и пересечение с валидацией.', True)
    else:
        cell('## 4. Проверка\nДля LLM проверяются настройки и пути. VLM и VLA также выполняют preflight. '
         'Проверка не гарантирует, что обучение поместится в память.', True)
    example = (', rewards' if policy.mode == 'rollout' else ', example') if policy and cfg.get('llm_grpo_worker_version') != 0 else ''
    cell('expected = ' + repr(counts) + '\n' + RUN + f'checked = pipeline("check"{example})')
    if kind == 'selection':
        cell('## 5. Отбор\nДля запуска измените START_TRAINING на True. Только STaR обновляет веса адаптера.', True)
    else:
        cell('## 5. Обучение\nПоменяйте False на True и выполните ячейку один раз. '
         'Следите за шагами и loss. Путь к результатам печатается при запуске.', True)
    inspect = policy and policy.mode == 'rollout' and cfg.get('llm_grpo_worker_version') != 0
    if inspect:
        cell('### Разбор шага посттренинга\nПосле обучения вызовите `inspect_update(result, step=1)` '
             'для сохранённого шага. Без номера откроется последний. Policy показывает, сколько обновлений '
             'уже прошло до генерации ответа. Группа может попасть в несколько шагов. '
             'В `update["rows"]` доступны первые токены и их логарифмы вероятностей. '
             'Сравните `old` и `current` только в позициях с `mask=True`. '
             'Вклад в loss уже учитывает вес ответа. Для больших батчей показаны первые 16 ответов.', True)
        cell(INSPECT)
    cell('START_TRAINING = False\nif START_TRAINING:\n    result = pipeline("train")'
         + ('\n    update = inspect_update(result)' if inspect else ''))
    if kind == 'diffusion' and info['kind'] == 'image':
        cell('## 6. Результат\nПосле обучения откройте сгенерированный пример. Веса и чекпоинты находятся в папке out.', True)
        cell("if START_TRAINING:\n    from IPython.display import Image, display\n    display(Image(filename=str(result / 'preview/generated.png')))")
    notebook = dict(nbformat=4, nbformat_minor=5, cells=cells, metadata={
        'kernelspec': {'name':'python3', 'display_name':'Python 3', 'language':'python'},
        'studio': {'title':title, 'section':'Pipelines', 'kind':kind, 'stage':stage, 'objective':cfg['method'] if kind in ('selection','distillation') else cfg['model_id'] if kind == 'diffusion' else policy.id if policy else 'grpo' if cfg.get('online_env') else (cfg.get('offline_method') if cfg.get('offline_method') != 'bc' else None),
                   'sha256':{k:hashlib.sha256(v.encode()).hexdigest() for k,v in files.items()}}})
    return notebook
