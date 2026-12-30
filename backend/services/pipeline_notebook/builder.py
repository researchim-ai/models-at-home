"""Generate executable notebooks from trusted, explicitly listed Studio sources."""
import hashlib
import pprint
import json
import re
from typing import Literal

from backend.services.posttraining import objective

from .runtime import MODEL_INPUTS, CHECK, DRIVER, IMPORTS, INSPECT, PREFERENCE_CHECK, REWARD_CHECK, RUN, SETUP
from .bundle import sources
from .validation import validate
from .environment import environment, setup
from .inputs import capture, snapshots


def build(kind: Literal['llm', 'vlm', 'vla', 'diffusion', 'distillation', 'selection', 'world', 'workflow'], raw: dict,
          *, run_all=False, include_data=False):
    if kind == 'workflow':
        from . import workflow
        cfg, params, files, visible = workflow.prepare(raw)
    elif kind in ('selection','distillation'):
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
    if kind == 'workflow':
        title = 'Native VLA' if params['modality']=='vla' else params['modality'].upper()+' · ' + ' → '.join('SFT' if k == 'sft' else policy.label for k in params['stages'])
        files['driver.py'] = workflow.DRIVER
        if not params['dataset_path']:
            include_data = False
    elif kind in ('selection','distillation'):
        title = 'LLM · ' + label
        files['driver.py'] = pipeline.DRIVER
    elif kind == 'diffusion':
        title = 'Diffusion · ' + info['name']
        files['driver.py'] = diffusion.DRIVER
    else:
        files['driver.py'] = DRIVER.format(imports=IMPORTS[kind], check=CHECK if kind != 'llm' else
        'settings = request.model_dump()\nnormalize(settings)\nprint("Configuration validated:", settings["stage"])')
    models = snapshots(params)
    target = params['modality'] if kind == 'workflow' else kind
    lock = environment(target, cfg)
    payload, inputs, size = capture(params,include_data,target)
    if payload:
        # Keep the number of cells independent of the number of image files.
        files['embedded.json'] = json.dumps(payload, separators=(',',':'), ensure_ascii=True)
    config_sha = hashlib.sha256(json.dumps(params,sort_keys=True,allow_nan=False).encode()).hexdigest()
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
    mode = ('**Run All запустит обучение после проверки.**' if run_all else
            'Run All выполняет проверку. Чтобы обучить модель, выставьте START_TRAINING = True в конце.')
    data_note = (f'В файл включены данные ({size:,} байт). Проверьте права на их публикацию.' if include_data
                 else 'Данные остаются по указанным путям.')
    if kind == 'workflow' and not params['dataset_path']:
        data_note = 'Задачи генерируются внутри ноутбука.'
    cell(f'# Models at Home · {title}\n\n{mode}\n\n{data_note} Внешние веса и чекпойнты остаются на диске. '
         'Проверьте пути, выбранный GPU и доверие к исходному коду модели. Сервер Studio не требуется.\n\n'
         '### 0. Окружение\n'
         'Используйте ядро Python с IPython. Для установки зафиксированных пакетов в чистое совместимое ядро '
         'задайте INSTALL_DEPENDENCIES = True в первой ячейке. Установка обращается к индексам pip и может '
         'скачать несколько гигабайт. Затем перезапустите ядро и верните False. '
         'REQUIRE_MATCH останавливает запуск при расхождении версий, настроек, модулей или проверяемых данных. '
         'Для изменённого эксперимента можно отключить строгую проверку. Даже при одинаковом seed вычисления '
         'на GPU и внешние генераторы могут давать разные результаты.', True)
    if kind=='workflow' and target=='vla':
        cell('### Проверка политики в симуляторе\nГенератор собирает демонстрации эксперта. До обучения, после BC и после GRPO проверяем одну и ту же серию стартов. Сравните долю успешных эпизодов и среднюю сумму наград.',True)
    elif kind == 'workflow':
        if params.get('benchmark'):
            cell('### Автоматическая проверка lm-eval\nНа итоговом адаптере проверяем задания '+', '.join(params['benchmark']['tasks'])+'. Датасеты загружаются отдельно. Лимит примеров задаёт размер подвыборки. В папке workflow/benchmark сохраняются результаты и трассы.',True)
        if target=='vlm':
            cell('### Изображения\n\nРазделяем данные по содержимому изображений. Все вопросы к одному кадру '
                 'попадают в одну выборку. holdout задаёт число отложенных изображений. '
                 'На проверке процессор видит только кадр и вопрос.', True)
        if target=='llm' and params['stages'].get('sft',{}).get('training_backend')=='unsloth':
            cell('В режиме Unsloth текстовый SFT обучается на всём диалоге, включая вопрос.',True)
        cell('### Этапы эксперимента\n\nПосле удаления повторов перемешиваем данные с фиксированным seed. '
             'Контрольные примеры исключаются из обоих обучающих наборов. При включённых SFT и посттренинге '
             'обучение политики начинается с весов адаптера SFT и нового оптимизатора. '
             'При holdout > 0 сравниваем ответы моделей на одинаковых вопросах. '
             'Метрика Exact Match проверяет совпадение после удаления пробелов по краям.', True)
    if kind == 'world':
        cell('### ' + cfg['architecture'] + '\n\nЭпизоды содержат T действий и T + 1 кадров. '
             'Проверка декодирует кадры и отделяет валидационные эпизоды. Обучение использует те же '
             'окна, нормализацию и оптимизатор, что и Studio. В final_model сохраняются world.json и веса.', True)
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
    if kind == 'diffusion':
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
    if models:
        cell('### Исходные веса\n'+'\n'.join(f"- {key} · {ref['repo']} · `{ref['revision']}`" for key,ref in models.items())
             +'\n\nЕсли исходной папки нет, проверяется локальный кэш Hugging Face. '
             'Для загрузки этой же ревизии из Hub разрешите FETCH_MODELS = True. '
             'Проверка хеша весов может занять время.',True)
    cell('FETCH_MODELS = False\n'+setup(lock,run_all) + '\n' + SETUP)
    cell('## 1. Настройки эксперимента\nИзменяйте поля config перед проверкой. '
         'Относительный output_dir создаётся в новой рабочей папке запуска.', True)
    if kind=='workflow' and target=='vla' and cfg['device']=='cpu':
        cell('Выбран CPU. Генератор демонстраций и обе фазы обучения выполняются локально.',True)
        cell('WORKFLOW_GPU = None')
    elif kind == 'workflow':
        gpu = next(iter(params['stages'].values()))['gpu_ids'][0]
        cell(f'В студии выбрана GPU {gpu}. Чтобы запустить все этапы на другой карте, укажите её номер '
             'в WORKFLOW_GPU. Например, на машине с одной картой укажите 0. '
             'Проверьте свободную память на этой карте. Смена устройства может повлиять на результат.', True)
        cell('WORKFLOW_GPU = None')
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
            chunks = [source[i:i+64000] for i in range(0,len(source),64000)] or ['']
            counts[name] = len(chunks)
            for i,chunk in enumerate(chunks):
                cell(f'files.setdefault({name!r}, {{}})[{i}] = {chunk!r}',hidden=True)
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

    if kind != 'workflow' and policy and cfg.get('llm_grpo_worker_version') != 0:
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
        cell('## 4. Проверка\nДля LLM проверяются настройки и пути. VLM, VLA и World Models также выполняют preflight. '
         'Проверка не гарантирует, что обучение поместится в память.', True)
    example = (', rewards' if policy.mode == 'rollout' else ', example') if kind != 'workflow' and policy and cfg.get('llm_grpo_worker_version') != 0 else ''
    # IPython clears indentation on whitespace-only lines, even inside docstrings.
    # Restore the original lines before checking or writing the training modules.
    blanks = {name:{i:line for i,line in enumerate(src.split('\n')) if line and not line.strip()}
              for name,src in files.items() if name.endswith('.py')}
    cell('blank_lines = {}',hidden=True)
    for name,lines in blanks.items():
        if lines:
            cell(f'blank_lines[{name!r}] = {lines!r}',hidden=True)
    source_sha = {k:hashlib.sha256(v.rstrip('\n').encode()).hexdigest() for k,v in files.items()}
    cell('snapshots = {}',hidden=True)
    for key,ref in models.items():
        cell(f"snapshots[{key!r}] = "+repr({**ref,'files':{}}),hidden=True)
        for i in range(0,len(ref['files']),100):
            chunk = dict(list(ref['files'].items())[i:i+100])
            cell(f"snapshots[{key!r}]['files'].update({chunk!r})",hidden=True)
    cell(MODEL_INPUTS,hidden=True)
    cell(f'config_sha = {config_sha!r}\ninputs = {inputs!r}\nsource_sha = {{}}',hidden=True)
    names = list(source_sha)
    for i in range(0,len(names),200):
        cell('source_sha.update('+repr({k:source_sha[k] for k in names[i:i+200]})+')',hidden=True)
    device_arg = ', gpu_override=WORKFLOW_GPU' if kind == 'workflow' else ''
    cell('expected = ' + repr(counts) + '\n' + RUN + f'checked = pipeline("check"{example}{device_arg})')
    if run_all:
        cell('## 5. Выполнение\nЯчейка ниже запустит эксперимент. Для проверки без запуска установите START_TRAINING = False.', True)
    elif kind == 'selection':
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
    cell(f'START_TRAINING = {run_all!r}\nif START_TRAINING:\n    result = pipeline("train"{device_arg})'
         + ('\n    update = inspect_update(result)' if inspect else ''))
    if kind=='workflow' and target=='vla':
        cell('## 6. Проверка политики\nВ поле `policy` указан путь к сохранённым весам. Сравните результаты эпизодов с одинаковым seed до обучения, после BC и после GRPO.',True)
        cell("if START_TRAINING:\n    steps = json.loads((result/'workflow/metrics.json').read_text(encoding='utf-8'))['completed']\n    print(steps['grpo']['policy'])\n    for row in steps['evaluate']['episodes']: print(row)")
    elif kind == 'workflow':
        if params.get('benchmark'):
            cell("if START_TRAINING:\n    benchmark=json.loads((result/'workflow/benchmark/result.json').read_text(encoding='utf-8'))\n    for row in benchmark['rows']: print(row)")
        cell('## 6. Результаты\nВ workflow/data лежат обучающие и отложенные примеры. '
             'Пути к адаптерам записаны в workflow/metrics.json.', True)
        cell("if START_TRAINING:\n    steps = json.loads((result/'workflow/metrics.json').read_text(encoding='utf-8'))['completed']"
             "\n    for key, step in steps.items(): print(key, {k:v for k,v in step.items() if k!='image'})"
             "\n    if 'evaluate' in steps:\n        comparison = json.loads((result/'workflow/comparison.json').read_text(encoding='utf-8'))"
             "\n        for task in comparison['rows'][:5]:"
             "\n            if task.get('thumbnail'):"
             "\n                from IPython.display import Image, display"
             "\n                import base64"
             "\n                display(Image(data=base64.b64decode(task['thumbnail'].split(',',1)[1])))"
             "\n            print({k:v for k,v in task.items() if k!='thumbnail'})")
    if kind == 'diffusion' and info['kind'] == 'image':
        cell('## 6. Результат\nПосле обучения откройте сгенерированный пример. Веса и чекпоинты находятся в папке out.', True)
        cell("if START_TRAINING:\n    from IPython.display import Image, display\n    display(Image(filename=str(result / 'preview/generated.png')))")
    notebook = dict(nbformat=4, nbformat_minor=5, cells=cells, metadata={
        'kernelspec': {'name':'python3', 'display_name':'Python 3', 'language':'python'},
        'studio': {'title':title, 'section':'Pipelines', 'kind':kind, 'stage':stage, 'objective':cfg['method'] if kind in ('selection','distillation') else cfg['model_id'] if kind == 'diffusion' else policy.id if policy else 'grpo' if cfg.get('online_env') else (cfg.get('offline_method') if cfg.get('offline_method') != 'bc' else None),
                   'environment':lock,'snapshots':models,'run_all':run_all,'embedded_bytes':size,'inputs':inputs,'config_sha256':config_sha,
                   'sha256':{k:hashlib.sha256(v.encode()).hexdigest() for k,v in files.items()}}})
    return notebook
