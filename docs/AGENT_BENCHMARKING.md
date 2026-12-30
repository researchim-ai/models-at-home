# Агентские бенчмарки

Откройте **Исследования → Бенчмарки → Агентские проверки**. Выберите benchmark,
установите его runtime, укажите модель из запущенного OpenAI-compatible endpoint,
проверьте среду и нажмите **Запустить агентский benchmark**. Вкладка запускает
agent/environment/evaluator, а не сравнение текстового ответа с эталонной строкой.

## Первый прогон

Нажмите **Настроить пробный запуск**. Студия оставит ваш адрес API и модель,
выберет одну задачу и ограничит агента двумя шагами. На задачу отводится до пяти
минут, на весь процесс — до получаса. Запуск нужно подтвердить отдельно.
Для τ-bench дополнительно укажите модель пользователя. При переключении между
бенчмарками Studio запоминает выбор задач и лимиты каждого в открытой форме.

В Terminal-Bench по умолчанию выбрана `session-window-debug`. Для другой выборки
найдите задачи по имени или включите **Только CPU** и нажмите **Выбрать найденные**.
Сам фильтр меняет только видимый список. Сводка **В запуске** показывает итоговый
набор. Снятие всех отметок возвращает первую задачу каталога и лимит 1.
Чтобы взять весь набор, снимите отметки и выберите **Без ограничения числа задач**.

Проверьте максимальные требования выбранных задач. **Поднять лимиты Docker**
меняет только настройки прогона. Проверьте также доступные ресурсы Docker Desktop
и место для образов на его томе. Из 66 задач версии 4.1.0 у 63 нет требования
к GPU, три указывают H100. Сюда не входит память, которую занимает сервер модели.
Для обновления индекса из манифеста Harbor используется
`.venv/bin/python scripts/refresh-terminal-resources.py`. Скрипт получает метаданные
задач и учитывает требования этапов агента и проверки.

Результаты подвыборок помечаются как частичные. Если оценщик выставил 0,
попытка входит в среднее. При сбое инфраструктуры попытка исключается.
Когда оценить не удалось ни одной попытки, прогон завершается с ошибкой.

## Что подключено

- **[Terminal-Bench 4.1](https://www.tbench.ai/run)**:
  `terminal-bench/terminal-bench@4.1.0`, Harbor 0.27.0, официальный Terminus-2.
  Registry разрешает задачи на content-addressed digests; native `lock.json`
  сохраняется в отчёте. Runtime работает с локальным Docker. Для задач с GPU
  проверяются тип видеокарты и наличие NVIDIA runtime в Docker. Наличие GPU не
  гарантирует, что конкретная задача поместится в её VRAM.
- **[SWE-bench Pro V2 Public / HARD-51](https://github.com/scaleapi/SWE-bench_Pro-os/tree/66f92766bba642462d4bbe5479e83f91f9211862/v2)**:
  закреплённый commit `66f92766bba642462d4bbe5479e83f91f9211862`,
  публичные 642 задачи или HARD-51. Используется официальный `HostMiniSweAgent`
  с mini-swe-agent 2.4.6: модель работает на host, команды — в контейнере.
  Agent phase следует `no-network` policy из task.toml. После получения
  `model.patch` агентский sandbox удаляется; официальный `PatchReplayAgent`
  применяет diff в свежем sandbox и запускает verifier. Итоговый resolution
  rate берётся из regrade; первый результат тоже сохраняется. V1 не подставляется
  вместо V2. При изменённых timeout/step limits это изменённый протокол.
- **[ARC-AGI-3](https://docs.arcprize.org/)**: официальный ARC-AGI Toolkit 0.9.10,
  публичные игры, native recordings и scorecard. Scaffold студии показывает модели
  видимую целочисленную сетку, state и доступные actions; JSON actions исполняет SDK.
  Сохраняются реальные game IDs с версиями, seed, действия и уровни. Контекст модели
  содержит последние 8 наблюдений/ответов; весь сохранённый trace доступен отдельно.
  Это Studio grid agent на выбранных играх, не заявление о результате всего ARC Prize.
  `sdk_score` сохраняется на исходной шкале SDK, без самовольного превращения в accuracy.
- **[τ-bench 2.0 text](https://github.com/sierra-research/tau2-bench/tree/989d3285ae669e49503324bdb9981bf14fccedeb)**:
  официальный frozen text manifest на commit
  `989d3285ae669e49503324bdb9981bf14fccedeb`. Явно выбираются agent model,
  simulated-user model, домен и язык. Поддерживаются airline / retail / telecom,
  языки en/es/pt/hi/zh/ko либо вся матрица. Лимит применяется к домену/языку,
  а не к общему числу сообщений. Один trial на задачу; mean reward не называется
  pass^k. Данные и scoring приходят из самого harness. Voice требует аудиомодели
  и отдельного audio pipeline и этим текстовым адаптером не оценивается.

## Окружения и модель

SDK устанавливаются кнопкой в общий Python Studio с ограничениями версий ML/API.
Для Terminal-Bench нужен только Harbor. SWE-bench дополнительно устанавливает
mini-swe-agent и загружает закреплённые исходники. При открытии каталога Studio
проверяет версии пакетов и ревизии локальных исходников SWE-bench и τ-bench.
Готовность Docker и доступ к модели проверяются отдельно при запуске.
 Harbor 0.27.0, OpenEnv 0.15.0 и ARC SDK 0.9.10 согласованы через FastMCP 4 и Pillow 13. Каталоги `.lab/agent-benchmark-runtimes` содержат состояние установки, а не venv. Исходники pinned harness хранятся отдельно; Docker/VM для задач по-прежнему нужны. Windows-host и все реальные benchmark suites этим не сертифицированы.

Запустите свою модель в [vLLM](https://docs.vllm.ai/en/latest/features/tool_calling.html),
[Ollama](https://docs.ollama.com/api/openai-compatibility) или другом совместимом сервере.
В форме укажите URL, включая `/v1`, и нажмите **Найти модели**. Обычно локальный
Ollama доступен по `http://127.0.0.1:11434/v1`. Harbor/τ моделям нужна поддержка
tool calling; ARC-модель должна возвращать валидные JSON actions. Preflight
проверяет доступность endpoint и наличие выбранного model ID; это не обещание
совместимости каждой модели с любым tool schema и не оценка её качества.

Ключи при необходимости задаются в окружении backend:

- `MAH_AGENT_POLICY_TOKEN` — endpoint агента;
- `MAH_AGENT_USER_TOKEN` — endpoint τ-пользователя (иначе используется policy token);
- `ARC_API_KEY` — необязательный ключ ARC; SDK также поддерживает anonymous access.

Ключи не вводятся в конфигурацию запуска и не передаются в process argv.
У τ они внедряются на границе LLM-запроса, не в serialized model arguments.
Нормализованные результаты и трейсы очищаются от credentials. Результаты
official harness остаются локальными артефактами; автоматически никуда не публикуются.
Платные Modal/Daytona sandboxes автоматически не запускаются.

## Проверки, метрики и артефакты

Preflight проверяет runtime, endpoint/models, Docker, доступный диск и RAM для
контейнера, а также GPU-container runtime для нефильтрованного Terminal-Bench.
Веса и VRAM модели обслуживаются выбранным inference server. У local моделей может отсутствовать pricing в LiteLLM: mini-swe-agent запускается
с `MSWEA_COST_TRACKING=ignore_errors`, чтобы отсутствие цены не останавливало
оценку. Нулевой native cost в таком случае не означает измеренную бесплатность
вычислений. Время не угадывается:
у контейнерных задач оно сильно зависит от image pulls, generation и verifier.
Лимиты CPU/RAM, шагов, agent/verifier phase и всего прогона сохраняются явно.

Запуски продолжаются при закрытии страницы. Есть история, остановка, общая очередь,
живой журнал harness и вкладка трейсов с действиями/наблюдениями, trial events и
результатами grading. У ARC события пишутся на каждом шаге; у Harbor траектории
читаются по мере сохранения самим framework; τ сохраняет диалоги и verdicts по
завершении симуляции. Это не фиктивная трансляция скрытого reasoning.

`result.json` содержит конфигурацию, версии, scope, metrics и native manifest /
lock metadata. `records.jsonl` — per-task результаты. `traces.jsonl` ограничен
128 MiB по умолчанию и 4 MiB на запись; сокращение отмечается. Исходные harness
артефакты находятся в `artifacts/harness/`, ARC recordings — в `artifacts/recordings/`.
`.lab` и `.runs` исключены из Git. Evaluation traces не добавляются автоматически
в тренировочные датасеты.

Ошибки Docker/model API/verifier отмечаются как infrastructure errors и не
превращаются в неправильные ответы модели. Resolution rate считается по valid
trials; рядом сохраняются полный размер выбранного набора и число ошибок.
Неполный набор, изменённые лимиты или другой scaffold нельзя напрямую ранжировать
против leaderboard. Полный dataset scope также не делает произвольный scaffold
эквивалентным официальной конфигурации.

![Агентские трейсы: контрольный ARC-прогон в изолированном workspace](screenshots/agent-benchmarking-traces.png)

## Что реально проверено

На 27 ноября 2026:

- Изолированно установлены и импортированы Harbor 0.27.0 / mini-swe-agent 2.4.6,
  ARC Toolkit 0.9.10 и официальный τ-bench 2.0 по закреплённому commit.
- Registry Terminal-Bench 4.1 разрешил реальную задачу
  `terminal-bench/vllm-deepseek-streaming` на content digest.
- Настоящий Harbor + Docker: oracle control получил 1.0, nop — 0.0.
- Официальный SWE HostMiniSweAgent создал патч в offline Docker sandbox;
  PatchReplayAgent в новом контейнере получил 1.0 на интеграционной Git-задаче.
- Официальный ARC SDK загрузил публичную `ls20`, выполнил действия, сохранил
  видимые grids, recordings и scorecard.
- Официальный τ text harness выполнил одну retail/en симуляцию и выставил reward.
- Через настоящий Studio API проверены discovery модели, preflight, start,
  trace record, очередь и stop.

Использован deterministic fixture endpoint. Это проверка интеграции, не качества
моделей. **Полные Terminal-Bench 4.1 и SWE Pro V2 public suites на реальных моделях
не запускались**, их GPU/container image workloads этим smoke не подтверждены.
[Машиночитаемый отчёт](agent-benchmarking-validation-2026-11-27.json).

## Проверка 26 декабря 2026 года

На RTX 3090 с Qwen2.5-3B-Instruct проверены запуск и оценка по одной задаче
Terminal-Bench и SWE-bench Pro V2. В обоих случаях за два шага модель получила 0.
В ARC-AGI-3 и τ-bench отдельно проверены SDK с тестовым сервером модели,
сохранение трейсов, очередь и остановка. [Метрики и параметры запусков](agent-benchmarking-validation-2026-12-26.json).

```bash
.venv/bin/python -m pytest backend/tests/test_agent_benchmarking.py -q
npm test -- src/test/agent-benchmarking.test.tsx
# Для smoke runtime должны быть установлены под указанным workspace root:
.venv/bin/python scripts/smoke-agent-benchmarks.py --root /path/to/workspace --report /tmp/agent-sdk-smoke.json
```
