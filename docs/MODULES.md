# Как устроена Studio

Для примера проследим, что происходит, когда вы выбираете Rank GRPO и скачиваете ноутбук.

1. Страница в [src/pages](../src/pages) хранит настройки эксперимента.
   Общие шаги, выбор алгоритма и кнопка экспорта лежат в [features/training](../src/features/training).
2. `PolicySelect` запрашивает список методов через `api.trainingObjectives`.
   [pipelines.ts](../src/api/endpoints/pipelines.ts) описывает запрос и тип ответа.
   [transport.ts](../src/api/transport.ts) выбирает адрес сервера и добавляет токен Studio.
   В настольном приложении порт и токен сообщает Electron.
3. [Маршруты пайплайнов](../backend/routes/pipelines.py) возвращают каталог из
   [реестра](../backend/services/posttraining/registry.py). Тот же реестр находит реализацию
   в процессе обучения. [policy.py](../backend/routes/policy.py) проверяет идентификаторы для обеих страниц.
4. `PipelineDownload` отправляет параметры в `POST /api/training/notebook/{kind}`.
   В [pipeline_notebook](../backend/services/pipeline_notebook) модуль `validation.py` использует
   схемы и нормализацию запуска из маршрутов LLM, VLM, VLA и World Models. Модуль `bundle.py` собирает
   разрешённые исходники, `runtime.py` содержит код запуска, `builder.py` формирует ячейки.
5. В ноутбуке выбранный алгоритм открыт для редактирования. Остальные зарегистрированные
   методы тоже включены, поскольку Python импортирует их при сборке реестра.
   Код запуска выполняется в отдельном процессе. Общие реализации функций потерь находятся
   в [homellm/training/rl](../models-at-home/homellm/training/rl).

### Проверка воспроизводимости

Параметры запроса `run_all` и `include_data` по умолчанию выключены. Они не входят в конфигурацию тренера.
`environment.py` читает метаданные пакетов интерпретатора обучения, раскрывает транзитивные зависимости
для текущей платформы и сохраняет версии без токенов и URL источников установки. `inputs.py` отвечает за
вложенные данные и привязку локальных снимков Hugging Face к ревизии. Ключ `metadata.studio` содержит версии,
проверяемые входы и контрольные суммы. Внешние таблицы до 64 МиБ проверяются по SHA-256. Для произвольных
локальных каталогов моделей, больших внешних датасетов и удалённых сервисов проверка содержимого не выполняется.

Для проверки на локальном текстовом чекпойнте запустите из корня проекта в окружении Studio

```bash
python -m pytest -q backend/tests/test_pipeline_export.py backend/tests/test_notebook_replay.py
python scripts/smoke-notebook-parity.py /path/to/Qwen2.5-1.5B-Instruct --gpu 0 --steps 5
```

Скрипт обучает адаптер в Studio и через экспорт в IPython. Перед запуском ноутбука перемещает исходный
учебный датасет и проверяет встроенную копию. Сравнивает нормализованные настройки, историю loss, награды
GRPO и каждый тензор адаптера. Если ответы не дают различающихся наград, проверка обновления весов не пройдёт.

## Последовательное обучение LLM, VLM и VLA

Вкладка [Пайплайн](../src/features/llm/WorkflowBuilder.tsx) использует [API запусков](../backend/routes/workflows.py) под `/api/training/workflows`. В `.pipelines/<id>` остаются план, разбиение данных, прогресс и ответы. Этапы SFT и посттренинга сохраняют собственные записи в `.runs`. В истории видны последние 50 пайплайнов.

- [workflow_plan.py](../backend/services/pipelines/workflow_plan.py) проверяет входы, собирает настройки через Quick Start и выбирает единый режим адаптера. Перед запуском и экспортом Studio сверяет отпечаток плана, включая данные и метаданные файлов модели.
- [workflow_data.py](../backend/services/pipelines/workflow_data.py) строит оба обучающих JSONL и контрольную выборку. Для задач Reasoning Gym используется [тот же генератор](../backend/services/environments/short_answers.py), что и у Environments.
- [workflow_vision.py](../backend/services/pipelines/workflow_vision.py) генерирует учебные изображения и читает локальные пары вопроса и ответа. Разбиение по хешу RGB-пикселей исключает перенос одного изображения между выборками. Ноутбук использует тот же код подготовки, загрузки модели и сравнения. Базовые веса загружаются отдельно.
- [workflow_action.py](../backend/services/pipelines/workflow_action.py) собирает демонстрации и запускает Native VLA. Один процесс сохраняет состояние оптимизатора между BC и GRPO. Повтор доступен с начала. Сравниваем три оценки на фиксированных seed.
- [workflow_benchmark.py](../backend/services/pipelines/workflow_benchmark.py) запускает выбранные задачи lm-eval для финального LLM-адаптера. Повтор бенчмарков проверяет контрольные суммы адаптеров и переносит готовое сравнение. Для просмотра трейсов API принимает `workflow_<id>` и проверяет наличие этапа в плане.
- [WorkflowLibrary.tsx](../src/features/llm/WorkflowLibrary.tsx) работает с `/api/training/workflows/library`. Шаблоны в `.pipelines/library` содержат параметры запроса. Для запуска нужно заново получить идентификатор плана.
- [workflow_run.py](../backend/services/pipelines/workflow_run.py) последовательно вызывает штатные тренеры. Ключ `initial_adapter` задаёт начальные веса политики. Чекпойнты оптимизатора между разными этапами не переносятся.
- [workflow.py](../backend/services/pipeline_notebook/workflow.py) объединяет исходники выбранных этапов с тем же кодом оркестрации. Запрос экспорта принимает исходный запрос и идентификатор проверенного плана. Автозапуск и вложение данных включаются отдельно.
- [smoke-workflow.py](../scripts/smoke-workflow.py) запускает Studio, повторяет сравнение на сохранённых адаптерах, затем выполняет экспорт в IPython. Сверяет все тензоры на обоих этапах, факт обновления политики и ответы моделей.

```bash
python scripts/smoke-workflow.py --action grid --save grid.ipynb
python scripts/smoke-workflow.py --action FetchReach-v4
# Заранее загрузите задачи в кэш Hugging Face и установите lm-eval.
python scripts/smoke-workflow.py /path/to/Qwen2.5-1.5B-Instruct --gpu 0 --benchmark arc_easy --benchmark hellaswag --limit 3 --save text-eval.ipynb
python scripts/smoke-workflow.py /path/to/Qwen2.5-1.5B-Instruct --gpu 0 --save example.ipynb
python scripts/smoke-workflow.py /path/to/Qwen2.5-1.5B-Instruct --backend unsloth --gpu 0 --save text-unsloth.ipynb
python scripts/smoke-workflow.py /path/to/Qwen3.5-4B --vision --backend transformers --gpu 0 --save vision.ipynb
python scripts/smoke-workflow.py /path/to/Qwen3.5-4B --vision --backend unsloth --gpu 0 --save vision-unsloth.ipynb
```

### Проверка воспроизводимости 30 декабря 2026 года

В каждом запуске сравнивались Studio и её экспорт в IPython на одной и той же видеокарте. Проверка требует точного совпадения тензоров адаптера по ключам после каждого этапа и всех контрольных ответов. Она также проверяет, что GRPO изменил веса SFT и норма градиента хотя бы на одном шаге была положительной.

| Модель | Движок | GPU | Адаптер | Совпало после SFT | Совпало после GRPO | Верно до обучения → SFT → GRPO |
| --- | --- | --- | --- | ---: | ---: | --- |
| Qwen2.5-1.5B-Instruct | Transformers | RTX 3090 Ti | LoRA | 112/112 | 112/112 | 1/4 → 1/4 → 1/4 |
| Qwen2.5-1.5B-Instruct | Unsloth | RTX 3090 Ti | LoRA | 112/112 | 112/112 | 1/4 → 2/4 → 2/4 |
| Qwen3.5-4B | Transformers | RTX 3090 Ti | QLoRA | 32/32 | 32/32 | 1/2 → 0/2 → 0/2 |
| Qwen3.5-4B | Unsloth | RTX 3090 | LoRA | 32/32 | 32/32 | 0/2 → 0/2 → 0/2 |

Параметры проверки зафиксированы в скрипте. Для LLM использованы 60 примеров умножения и по три шага каждого этапа. Для VLM взяты 22 изображения с кругами, два шага SFT и четыре шага GRPO. Seed равен 42. Контрольные выборки слишком малы для выводов о качестве модели. У VLM различались карты и режимы квантизации, поэтому сравнивать движки по этим баллам нельзя.

Для VLM-пайплайна включены детерминированные операции PyTorch. При выборе Unsloth в этом режиме отключена компиляция блоков. В режиме с компиляцией на Qwen3.5-4B при повторе наблюдались расхождения уже на этапе SFT. На другом оборудовании или после изменения зависимостей проверку следует повторить.

## Карта проекта

Каждый раздел открывается со страницы в `src/pages`. Например, [TrainingStudio](../src/pages/TrainingStudio.tsx)
управляет выбором вкладки. Код вкладок находится в [features/llm](../src/features/llm).
По тому же принципу разделены [экран VLM](../src/features/vlm) и [общие компоненты обучения](../src/features/training).
Для VLA отдельно вынесены [пресеты и просмотр действий](../src/features/vla).

| Задача | Где искать | Что проверить после изменения |
| --- | --- | --- |
| Загрузить собственную архитектуру LLM | [models/registry.py](../backend/services/models/registry.py) и [text_adapter.py](../backend/services/models/text_adapter.py) | Загрузка с нуля и из сохранённых весов. Для нового типа также проверьте схему запроса, конструктор и список моделей в UI. |
| Выбрать процесс обучения | [pipelines/stages.py](../backend/services/pipelines/stages.py) | У каждой стадии из схемы есть исполняемый файл. В ноутбук попадает тот же модуль. |
| Изменить выбор задач и автоматические раунды | [curriculum.py](../backend/services/trainers/curriculum.py) и [rounds.py](../backend/services/trainers/rounds.py) | Приоритеты из тренировочных групп, смена задач, восстановление раунда. |
| Добавить визуальную среду | [visual.py](../backend/services/environments/visual.py) и [frames.py](../backend/services/trainers/frames.py) | Генерация данных и добавление кадров в отдельные траектории. |
| Изменить синхронизацию GRPO | [replicas.py](../backend/services/trainers/replicas.py) и [distributed-grpo.py](../scripts/distributed-grpo.py) | Распределение запросов и объединение градиентов перед ограничением нормы. |
| Изменить общую математику GRPO | [trainers/policy.py](../backend/services/trainers/policy.py) и [update.py](../backend/services/trainers/update.py) | Обновление весов, маска ответа, KL, SDPO, повтор шага после переполнения FP16. |
| Изменить генерацию ответов | [Текст](../backend/services/llm_native_trainer.py) и [изображения](../backend/services/vlm_native_trainer.py) | Оба тренера используют PolicyUpdate. Каждый отвечает за собственный ввод, сбор ответов и сохранение состояния. |
| Подготовить данные для наград | [datasets](../backend/services/datasets) | Эталонный ответ отделён от промпта. Текстовый загрузчик отклоняет записи с изображениями. |
| Добавить награду | [rewards/registry.py](../backend/services/rewards/registry.py) | Проверьте дробные оценки, пустой эталон, повторяющиеся слова и старые чекпойнты. |
| Настроить ускорение | [accelerators](../backend/services/accelerators) | Проверьте импорт Unsloth до Transformers и выбор attention. В нативном текстовом GRPO отключён fused CE. |
| Подключить симулятор | [simulation](../backend/services/environments/simulation) и [adapters.py](../backend/services/environments/adapters.py) | Реализуйте reset, step, close и action_space. Обновите Connection и форму подключения. |
| Добавить источник данных | [data_catalog.py](../backend/services/environments/data_catalog.py) | Проверьте уникальность ID и поддержку формата в импортёре. Источники разделены на общие, терминальные и RL. |
| Добавить бенчмарк | [benchmarking/suites](../backend/services/benchmarking/suites) и [catalog.py](../backend/services/benchmarking/catalog.py) | Выберите протокол запуска и основную метрику. Для нового движка нужен обработчик в runner. |

## Справка об алгоритмах

Общий [Guide](../backend/services/lesson.py) хранит формулу и три пары текстов в порядке
английский, русский. В `use` объясните, для каких данных нужен метод. В `experiment`
предложите одно воспроизводимое действие. В `diagnostic` назовите наблюдаемый симптом
и проверку. Пишите про поведение реализации в студии.

Для посттренинга добавьте `guide=Guide(...)` в `POLICY` самого метода.
Реестр проверяет карточку при регистрации. Маршрут `/api/training/objectives`,
селектор, каталог и ноутбук используют тот же объект. Пример JSONL зависит от режима
обучения и модальности. См. [пример модуля](POSTTRAINING.md#если-добавляете-модуль-вручную).
Для остальных режимов есть небольшие модули рядом с тренерами, которые загружает
`/api/training/guides`. Ключами служат этап, семейство diffusion, архитектура мира
или тип действий VLA и идентификатор самостоятельной политики. Для нового раздела
подключите его словарь в `training_guides` и передайте ключ в `ContextLesson`.
Тяжёлые ML-библиотеки для показа справки не нужны.

## Настройки методов

В `Objective.parameters` можно объявить набор числовых полей `Scalar`.
Например, для собственного метода с ограничением преимущества импортируйте
`Scalar` из `..contract` и добавьте аргумент в конструктор `Objective`.

```python
parameters=(Scalar("cap", "Advantage cap", "Предел преимущества", 1.0, 0.1, 5.0, 0.1),),
```

Функция преимущества или потерь читает значение через `rl.policy_params["cap"]`.
Идентификатор, две подписи, исходное значение, минимум, максимум и шаг слайдера
определяются в Python. Смотрите [пример SAPO](../backend/services/posttraining/algorithms/sapo.py).
Студия проверяет ключи и границы, показывает поля в LLM, VLM и Playground,
сохраняет переопределения в конфигурации запуска и экспортирует их в ноутбук.
Изменение эффективных значений меняет подпись чекпоинта. Песочница хранит
настройки каждого метода отдельно. Для методов предпочтений общий класс
`PreferenceLoss` задаёт β, его подпись, диапазон и наличие дополнительного поля γ.
Отдельные протоколы сбора данных и новые типы ввода требуют реализации в тренере.

## Куда добавлять код

| Изменение | Начните здесь |
| --- | --- |
| Метод посттрейнинга | [Пример с проверкой на четырёх наградах](POSTTRAINING.md) |
| Новый раздел API | Создайте модуль в [endpoints](../src/api/endpoints), экспортируйте объект с именем на `Api` и подключите его в [client.ts](../src/api/client.ts). |
| Поток метрик или ответ чата | [streams.ts](../src/api/streams.ts) отвечает за WebSocket и потоковые ответы. |
| Общий элемент управления запуском | Добавьте компонент в [features/training](../src/features/training) и экспортируйте его из `index.ts`. |
| Новая группа запросов FastAPI | Опишите маршруты в [routes](../backend/routes), подключите роутер в [api.py](../backend/api.py), вынесите вычисления в [services](../backend/services). |

Модули запросов импортируют транспорт и типы напрямую. Импорт `client.ts` изнутри
`endpoints` создаст цикл. В Python оставляйте тяжёлые импорты внутри функций обучения,
чтобы запрос каталога не загружал Torch до инициализации Unsloth.

## Быстрая проверка границ модулей

```bash
npm run typecheck
npm test -- src/test/api-modules.test.ts
python -m pytest -q backend/tests/test_modular_training.py backend/tests/test_pipeline_export.py backend/tests/test_studio_modules.py
```

Тест клиента проверяет, что каждый метод доступен через общий API и соседний раздел
не перезаписал его. Тесты Python проверяют регистрацию, импорт без ML-библиотек
и наличие исходников каждого алгоритма в обоих типах ноутбуков.
Для проверки градиентов нового метода добавьте отдельный численный тест.
