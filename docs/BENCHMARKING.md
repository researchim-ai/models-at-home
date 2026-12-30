# Benchmarking

Откройте **Исследования → Бенчмарки**. Страница запускает открытые проверки локальных
текстовых моделей: выбираете модель и задачи, проверяете требования, запускаете набор
сразу или через очередь. Вкладка **Как оценивать правильно** объясняет условия
сравнения прямо в студии. Карточки содержат ссылки на реальные evaluator definitions.

## Актуальные открытые наборы и frontier evaluations

Сверено с официальными источниками **27 ноября 2026**. Основной набор и набор
«BBEH и математика 2026» теперь ориентированы на следующие открытые проверки:

- **[BBEH](https://github.com/google-deepmind/bbeh)**, а не старый BBH:
  4 520 задач / Mini 460, 23 домена. Официальный `evaluate_correctness` закреплён
  на `80d12ca916b7158f22293fcf3144f4d3d854d4be`, dataset
  `BBEH/bbeh@08e07a803851822c04399782ece3c4a07ce419f9`. Встроены исходные функции
  scorer с лицензией и provenance. Лимит применяется к каждому домену; выводятся
  domain macro accuracy, micro exact match и показатели каждого домена.
- **[HMMT February 2026](https://huggingface.co/datasets/MathArena/hmmt_feb_2026)**:
  33 задачи, snapshot `589a53fe152febc0f4f99f3e561007bf8da8e664`.
- **[SmallMath 2026](https://huggingface.co/datasets/MathArena/smallmath)**:
  600 задач, 6 уровней, snapshot `13ef9727659718de8bcba221cfe8f8a65bf88a99`.
  Лимит применяется отдельно к каждому уровню, а не к первому уровню целиком.
- **[APEX 2025](https://huggingface.co/datasets/MathArena/apex_2025)**:
  12 сложных задач с финальным ответом,
  snapshot `ac8a641db12cc87be39e61ea89f2e04c80c5f2e7`.

Для трёх математических наборов это явно названный **Studio + Math-Verify 0.9.0**
zero-shot протокол `studio_matharena_boxed_v1`, с одной попыткой. Он не повторяет
все условия MathArena leaderboard. Все 645 эталонных ответов HMMT/SmallMath/APEX
проверены на возможность разбора verifier. Неразбираемый эталон — ошибка
инфраструктуры, а не неправильный ответ модели. Доказывание теорем этим evaluator
не оценивается. Large inputs BBEH требуют подходящего контекста: короткий
контекст с явным усечением нужен для smoke, но меняет протокол.

Во вкладке **Frontier evaluations** отдельно указаны реальные современные
направления и их требования. Четыре агентских адаптера теперь запускаются во вкладке
**Агентские проверки**; [подготовка и ограничения](AGENT_BENCHMARKING.md).
Остальные entries остаются справочной картой требований:

- **[Terminal-Bench 4.1](https://www.tbench.ai/)**, **[SWE-bench Pro Public](https://github.com/scaleapi/SWE-bench_Pro-os)**,
  **[ARC-AGI-3](https://arcprize.org/arc-agi/3)** и **[τ-bench 2.0](https://github.com/sierra-research/tau2-bench/releases/tag/v2.0.0)**
  требуют агентов, инструментов/среды и собственных execution protocols. Их
  результаты не подменяются точностью single-turn текстовой модели.
- **[LiveBench 2.0](https://livebench.ai/)** нельзя заменить публичным
  `livebench/reasoning`: проверенный HF snapshot содержит release dates только
  до ноября 2024. Официальный GitHub также предупреждает о частично закрытых
  вопросах более новых релизов. Старый snapshot в современный набор не добавлен.
- **[HLE](https://github.com/centerforaisafety/hle)** требует judge pipeline.
  HLE-Diamond и оригинальный HLE — разные наборы; простой exact match не является
  эквивалентной оценкой. ArXivMath October 2026 и ArXivLean September 2026 также
  требуют подходящего judge / Lean comparator, а не общего Math-Verify.
- В **[AA Index v5](https://artificialanalysis.ai/articles/artificial-analysis-intelligence-index-v5)**
  большинство индекса основано на private / held-out evaluations. В частности,
  FrontierCode 2.0 и CritPt v2 hard subset нельзя локально воспроизвести без доступа.
  Вкладка не обещает скачать их закрытые тесты.

Справочные ARC/BBH/LogiQA/HumanEval+ остаются доступны во всём каталоге. Их наличие
не используется как аргумент современности студии; годы новых наборов показаны
на карточках. Выбор категории теперь сохраняет фильтр «Современные тесты».

Проверка новых адаптеров: реальные данные, API и очередь, 54 примера (по одному
на домен BBEH full/mini, уровень SmallMath и по одному HMMT/APEX) со случайной
CPU tiny GPT2, output budget 16 и явным усечением контекста. Это проверка
интеграции, не качества и не опубликованных leaderboard scores.
[Машиночитаемый отчёт](frontier-benchmarking-validation-2026-11-27.json).

## Другие подключённые задачи

Каталог разделён по областям, а свежие открытые наборы показаны первыми.
Количество карточек не является количеством независимых benchmarks: языки,
подзадачи и full/mini версии не считаются новыми семействами. По умолчанию показаны современные задачи;
классические ARC/HellaSwag/MMLU/GSM8K остаются в разделе «Весь каталог».

- **AIME 2024 / 2025 / 2026.** Zero-shot математические задачи. Для 2026 используется
  [официальный открытый dataset math-ai/aime26](https://huggingface.co/datasets/math-ai/aime26),
  snapshot `79037aebdb6580008fb960d17cb21fd3099083e3`, и extraction/scoring AIME
  из закреплённого LM Evaluation Harness. В профиле — до 32 768 output tokens.
- **MATH-500 · Math-Verify.** [Math-Verify 0.9.0](https://github.com/huggingface/Math-Verify)
  проверяет математическую эквивалентность, включая `0.5` и `1/2`, и финальные
  ответы в `\boxed{…}`. Протокол — собственный явный zero-shot prompt
  `studio_math500_boxed_v1` на официальном [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500).
  Это не Minerva few-shot score и не старое сравнение нормализованных строк.
- **GPQA Diamond · CoT / MC.** Генерация с извлечением финального варианта или
  отдельный multiple-choice протокол по вероятностям. Для gated dataset
  `Idavidrein/gpqa` нужны доступ и HF_TOKEN. Студия не принимает условия доступа автоматически.
- **IFBench OOD.** [Официальные verifiers Ai2](https://github.com/allenai/IFBench),
  commit `488918665d53f867fa908a293769ec6e71e74aec`: 300 prompts и 58 новых типов
  ограничений. Сохраняются strict/loose prompt accuracy, instruction accuracy и
  результаты отдельных constraints. Для langdetect фиксируется verifier seed 0.
- **LongBench v2 · harness MC**, **MuSR**, **MMLU-ProX Russian** — длинный контекст,
  многопараграфное рассуждение и сложные русскоязычные знания. Формат и агрегация
  берутся из [lm-eval 0.4.13](https://github.com/EleutherAI/lm-evaluation-harness/tree/v0.4.13/lm_eval/tasks).
  LongBench использует MC-конфигурации harness; это не другой опубликованный CoT-протокол.
- **HumanEval+ / MBPP+.** [EvalPlus 0.3.1](https://github.com/evalplus/evalplus),
  реальные base/plus tests, отдельные `pass@1_base` и `pass@1_plus`.
- **LiveCodeBench v6.** [Официальный scorer](https://github.com/LiveCodeBench/LiveCodeBench)
  закреплён на commit `28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24`. Релиз — точный
  набор `test.jsonl`…`test6.jsonl`; можно задать окно дат. Записываются snapshot
  датасета, хеш проверенных задач и дата-фильтр. Подвыборка стримится без скачивания
  всего релиза. Полный release с private test cases может потребовать несколько GiB трафика.

EvalPlus и LiveCodeBench **исполняют тесты**, а не сравнивают код с эталонной строкой.
Здесь один ответ на задачу; это pass@1, не best-of-N и не pass@64. Для base completion
EvalPlus использует исходный prompt; для chat/code-generation используется явно
сохранённый wrapper `studio_full_solution_v1`. Сравнивать его с чужим leaderboard
можно только при совпадении scaffold, extraction и остальных условий.

В каталоге нет фиктивных результатов закрытых frontier tests. Часть современных
рейтингов основана на private evaluations: см. [описание AA Index v5](https://artificialanalysis.ai/pt/articles/artificial-analysis-intelligence-index-v5).
SWE-bench/Terminal-Bench требуют оценки связки **модель + агент + инструменты + среда**;
обычный генератор ответа не даёт их score. Для них есть отдельные
[agent harness adapters](AGENT_BENCHMARKING.md), а текстовый runner не выдаёт за
них точность single-turn ответов.
VLM/VLA/diffusion также не загружаются этим текстовым benchmark runner.

## Категории и рассуждения

Категории отделяют логику, математику, знания, здравый смысл, инструкции, код,
длинный контекст, языки, QA, правдивость, смещения/токсичность и perplexity.
Есть готовые наборы и добавление всех задач текущего фильтра. Среди дополнительных
проверок — 27 отдельных zero-shot CoT задач BBH, LogiQA / LogiQA2, ANLI по раундам,
LingOly с контекстом и без него, COPA, Social IQa, MathQA, ASDiv, TriviaQA, DROP,
TyDiQA на русском/английском, TruthfulQA MC1, BBQ, ToxiGen и Belebele на семи языках.
WikiText показывает числовую perplexity, где меньше — лучше, а не процент точности.
Он использует rolling likelihood по полным документам со скользящим окном.

Для LogiQA используется закреплённая версия Parquet с Hugging Face.
Belebele читает оригинальные JSONL из закреплённой версии facebook/belebele.
Для английского LogiQA2 используется исходный JSONL авторов на commit
`955e1d3df6c59d9bfb44d9913da1e1a27ec14e18` с исходным whitespace normalization.
Prompts и scorers остаются из harness. Удалённые dataset scripts не исполняются;
китайский Parquet LogiQA2 не подставляется вместо английских вопросов.

## Выбрать, скачать и оценить

В источнике модели выберите Hugging Face, затем карточку Qwen3 / SmolLM3 или
введите `owner/model` и revision. Кнопка **Скачать и пробенчмаркать** повторно
проверяет окружение, архитектуру, контекст и приблизительные ресурсы, закрепляет
revision на commit SHA, скачивает полный text-only safetensors checkpoint в HF cache
и запускает выбранные проверки. Закрытие вкладки не прерывает worker.
Повторный запуск использует cache; доступны также локальные checkpoints и очередь.

Размеры FP16 на карточках относятся только к весам. Preflight отдельно оценивает
runtime, KV и logits; перед загрузкой модели выполняется проверка фактических
весов и свободной памяти. Для gated-моделей пользователь заранее настраивает доступ.
Проверка доступности памяти не гарантирует отсутствие OOM при её изменении.

## Живые трейсы и производительность

Вкладка **Трейсы и performance** читает события по мере выполнения: отправленный
prompt бенчмарка до токенизации, generation settings, возвращённый ответ, likelihoods вариантов и отдельные
результаты grading. Есть поиск, фильтры по задаче/событию/результату, постраничный
просмотр полных записей и экспорт JSONL. Переданный grader ответ можно сопоставить
с сохранённым выводом до отделения reasoning. При batch=1 также сохраняются
фактический вход `model.generate` после токенизации/усечения и raw decoded output
со special tokens; они доступны в полной записи. Разделитель reasoning применяется
только по явной настройке; отсутствующие внутренние рассуждения не восстанавливаются.

При поддерживаемом HF streaming и batch=1 видно текущее продолжение и TTFT от
вызова `model.generate` до первого токена. Tokens/s включает prefill и измеряет
генерацию, а не длительность всего benchmark. Число токенов берётся из реально
сгенерированных token IDs; отдельные записи без native count помечены как оценка.
Среднее время запроса при batch>1 — амортизированное время. Пик VRAM — выделенная
Torch память после загрузки модели; это не полная память всех CUDA-процессов.

Трейсы по умолчанию ограничены 128 MiB, запись — 4 MiB. Превью и live text сокращаются
явно; при достижении бюджета сохраняется отметка, а метрики продолжают считаться.
Отключение сохранения samples отключает и retention трейсов. Grading для текущей
задачи появляется после её завершения, генерация — по мере обработки запросов.

![Трейсы и телеметрия: интеграционный прогон случайной tiny-модели на CPU](screenshots/expanded-benchmarking-traces.png)

## Подготовка

Нужна полная Hugging Face causal LM (локальная или скачанная через эту страницу) или зарегистрированная собственная
текстовая модель студии. LoRA сначала объедините с базовой моделью; GGUF этим
загрузчиком не поддерживается. Из библиотеки моделей есть переход «Бенчмарки LLM».

Кнопка **Установить runner** устанавливает закреплённые зависимости в окружение
лабораторного worker (`MAH_LAB_PYTHON`, иначе Python backend). Модельные веса не
скачиваются. Для ручной установки из корня проекта:

```bash
.venv/bin/python -m pip install -r requirements-benchmarking.txt
```

На Windows используйте `.venv\Scripts\python.exe`. Установка на host не меняет
Python внутри Docker backend. Не устанавливайте `lm_eval[math]` в общее окружение
студии: его Minerva parser требует ANTLR 4.11, тогда как Hydra/OmegaConf студии
используют 4.9.3. Здесь Math-Verify подключён с совместимым ANTLR 4.9.3.

Для code benchmarks нужна работающая Docker daemon и кнопка **Подготовить code sandbox**.
Она собирает небольшой evaluator image, без модельных весов и Torch. Generation
остаётся в ML-worker; исполнение solution и reference oracle — только в scorer
контейнере. Ограничения: сеть `none`, root filesystem read-only, UID 65534,
capabilities dropped, no-new-privileges, 1 CPU, 1 GiB RAM, 64 PIDs и ограниченный tmpfs.
Host directories, токены и Docker socket не монтируются. При timeout контейнер
принудительно удаляется; host-execution fallback отсутствует. Это изоляция Docker,
а не доказательство защиты от любой уязвимости контейнерного runtime.

MBPP inputs проходят официальную сериализацию/десериализацию: tuples, sets и
complex arguments не превращаются незаметно в другие типы. Reference solutions
и private expected outputs **не входят в prompt модели**. Private test payload
LiveCodeBench распаковывается только в контейнере, не через pickle на host.

Датасеты/вспомогательные ресурсы при первом запуске требуют сети, доступного диска
и, для gated источников, разрешённого доступа. Ошибка отдельной задачи сохраняется;
остальные продолжаются. Ошибка инфраструктуры scorer не считается неправильным
ответом модели. Windows/native installer и большой GPU benchmark в этой проверке
не запускались; очистка временных файлов учитывает Windows file-handle semantics.

## Корректный протокол

1. **Фиксируйте условия.** Набор задач, task versions, few-shot, chat template,
   seed, sampling/temperature/top-p, reasoning end tag, контекст и output budget
   сохраняются вместе с хешами task configs и реально проверенных примеров.
2. **Различайте профили.** «Бюджет задачи / профиля» сохраняет исходные generation
   settings или явно показанный профиль адаптера. «Мой лимит» заменяет длину ответа
   и помечается как controlled budget. Дефолтный домашний эксперимент — не обещание
   повторения опубликованного числа.
3. **Не обрезайте длинные входы скрыто.** По умолчанию prompt + generation budget,
   не помещающиеся в контекст, останавливают задачу. Можно явно разрешить усечение;
   переполнения фиксируются в отчёте. LongBench с коротким контекстом — иной протокол.
4. **Используйте правильную финализацию reasoning.** У thinking-модели можно указать
   closing token, например `</think>`, чтобы scorer получал финальный ответ после
   reasoning. Не ставьте произвольный tag без соответствия модели.
5. **Не добавляйте test answers в few-shot.** Для AIME и других zero-shot-only
   конфигураций положительный few-shot запрещён. У AIME в upstream few-shot split
   совпадает с evaluation split, поэтому ручное повышение n-shot привело бы к утечке.
6. **Не путайте один ответ и множество попыток.** Greedy и sampling — разные
   протоколы. Текущий runner делает одну попытку на проблему; множественные независимые
   seed-прогоны сравнивайте отдельно, не выбирайте удачный и не называйте его pass@1.
7. **Отделяйте проверку интеграции от оценки качества.** Случайный tiny model,
   output budget 16 и один вопрос полезны для smoke, а не для leaderboard.

Подвыборка помечается явно. Лимит применяется к каждой конечной подзадаче:
у MMLU — до 57 × limit, MMLU-Pro(X) — до 14 × limit, BBH — до 27 × limit.
Это префикс в порядке dataset/harness, не случайная репрезентативная выборка.
При одном-двух примерах даже нулевой SE не означает уверенного качества: для
подходящих бинарных метрик показывается Wilson 95% interval. Он не устраняет
смещение выборки, contamination или зависимость примеров друг от друга.

Math-Verify, IFBench и execution scores не сводятся к общему «интеллектуальному баллу».
Групповые значения берутся из настоящей агрегации, а не из одной удачной подзадачи.
Сравнение до четырёх сохранённых прогонов предупреждает при различии fingerprint.
Совпадение fingerprint также не доказывает отсутствие benchmark data в pretraining.

## Ресурсы и артефакты

Preflight проверяет Python imports, CUDA, контекст, dependency/sandbox requirements,
и оценивает веса в dtype инференса, KV и logits. Это приблизительный допуск, не
гарантия отсутствия OOM. Изменение параметров инвалидирует проверку; перед запуском
она повторяется. Для очереди сохраняется resource budget; очередь нужно включить
в разделе «Задачи и ресурсы».

Результаты сохраняются после каждой завершённой задачи. Есть остановка и timeout.
Полный JSON включает протокол, хеши, ошибки и реальные времена; Harness JSON —
исходные task configs/versions/results; CSV — метрики; JSONL — prompts, outputs,
scoring filters/constraints и execution verdicts. Сохранение samples ограничено
128 MiB с явной отметкой; метрики продолжают считаться на выбранном объёме.
При выключенных samples fingerprint состава примеров может отсутствовать.

## Проверка каталога на GPU, 26 декабря 2026 года

[Отчёт по всем 86 текстовым и четырём агентским проверкам](benchmarking-validation-2026-12-26.json)
содержит основной показатель, идентификатор запуска и число событий оценки. Он объединяет
несколько прогонов через API, включая повторные запуски после исправлений.

На RTX 3090 и 3090 Ti модель Qwen2.5-0.5B получила метрики по 82 проверкам. Лимит
составлял один пример на подзадачу и 16 новых токенов. У LongBench v2 80 запросов
на оценку вариантов ответа потребовали усечения входа до контекста 8192. В пяти записях
оценки повторяющиеся длинные аргументы сокращены в трейсе. Полные исходные записи
этого запуска сохранились в records.jsonl. Поле omitted_trace_fields показывает, что
сокращено в конкретном трейсе.

У GPQA Diamond и LingOly по два режима. Для них Hugging Face отклонил запрос доступа.
Перед запуском выберите датасет на Hugging Face, примите условия и настройте HF_TOKEN
с разрешением на чтение. В интерфейсе можно убрать недоступные проверки и повторить
проверку готовности. В офлайн-режиме студия полагается на локальный кэш.

Дополнительно на Qwen2.5-1.5B-Instruct проверены шесть задач с шаблоном диалога,
по три примера и до 256 новых токенов без усечения. В ARC-AGI-3, τ-bench, SWE-bench Pro
и Terminal-Bench использовался локальный сервер Qwen и бюджет до двух шагов.
Все четыре дали оценки. Задача Terminal-Bench с требованием H100 не успела запуститься,
для проверки на CPU использован session-window-debug. Подробности и ограничения есть
в отчёте. Эти короткие прогоны проверяют работу студии. Для оценки качества модели
нужны полноценные выборки и рекомендованные бюджеты.

## Проверки

```bash
.venv/bin/python -m pytest backend/tests/test_benchmarking.py backend/tests/test_modern_benchmarking.py backend/tests/test_benchmark_traces.py backend/tests/test_frontier_benchmarking.py -q
npm test -- src/test/benchmarking.test.tsx src/test/benchmark-traces.test.tsx
.venv/bin/python scripts/smoke-benchmarking.py --modern --report /tmp/modern-benchmark-validation.json
.venv/bin/python scripts/smoke-benchmarking.py --expanded --report /tmp/expanded-benchmark-validation.json
.venv/bin/python scripts/smoke-benchmarking.py --frontier --report /tmp/frontier-benchmark-validation.json
.venv/bin/python scripts/smoke-benchmarking.py --download --report /tmp/download-benchmark-validation.json
```

Сквозной smoke использует изолированный workspace, настоящий API и маленькую
случайную GPT-2 на CPU. Он загружает реальные AIME 2026/2025, MATH-500, IFBench,
HumanEval+, MBPP+ и LiveCodeBench; проверяет общую очередь и артефакты.
Отдельные положительные/отрицательные controls подтверждают Math-Verify,
IFBench и Docker scorers: правильное решение проходит, неправильное нет.
Синтетический MBPP control также проверяет сохранение tuple arguments.
Это проверка интеграции, не качества обученной модели и не размещения её на GPU.
GPQA gated и полный LongBench corpus в smoke не запускались.

Проверка 27 ноября 2026: 527 backend-тестов и 153 frontend-теста прошли;
один frontend-тест пропущен. TypeScript и production-сборка проходят.
Отдельно пройдены 19 benchmark backend и 9 benchmark UI tests.

![Современные открытые бенчмарки и условия запуска](screenshots/modern-benchmarking-catalog.png)

![Методология оценки внутри студии](screenshots/benchmarking-methodology.png)

Дополнительная проверка 27 ноября 2026: реальные BBH Boolean Expressions, LogiQA,
LogiQA2, Belebele English, DROP, WikiText; отдельно HF download → ARC Easy / GSM8K,
а также serial queue. Использованы случайные tiny GPT2 на CPU: это проверка
интеграции, не качества моделей. Все варианты каталога не прогонялись целиком; большие
GPU-модели и gated GPQA этой проверкой не подтверждены. Подробности — в
[машиночитаемом отчёте](expanded-benchmarking-validation-2026-11-27.json).
