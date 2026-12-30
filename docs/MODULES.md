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
   схемы и нормализацию запуска из маршрутов LLM, VLM и VLA. Модуль `bundle.py` собирает
   разрешённые исходники, `runtime.py` содержит код запуска, `builder.py` формирует ячейки.
5. В ноутбуке выбранный алгоритм открыт для редактирования. Остальные зарегистрированные
   методы тоже включены, поскольку Python импортирует их при сборке реестра.
   Код запуска выполняется в отдельном процессе. Общие реализации функций потерь находятся
   в [homellm/training/rl](../models-at-home/homellm/training/rl).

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
