# World Models: датасеты и подготовка эпизодов

Откройте **World Models → Датасеты**. Это первый экран раздела; готовые модели,
обучение, rollout и история доступны соседними вкладками. Справка по JSONL находится
в отдельной вкладке «Формат эпизодов».

## Доступные наборы

- [PushT — lerobot/pusht](https://huggingface.co/datasets/lerobot/pusht): 206 эпизодов,
  10 FPS, кадры 96×96, действия и состояния по 2 координаты. Удобный стартовый набор.
- [ALOHA Sim Transfer Cube](https://huggingface.co/datasets/lerobot/aloha_sim_transfer_cube_human):
  50 эпизодов, 50 FPS, верхняя камера 640×480, действия/состояния 14D.
- [ALOHA Sim Insertion](https://huggingface.co/datasets/lerobot/aloha_sim_insertion_human):
  50 эпизодов, 50 FPS, верхняя камера 640×480, действия/состояния 14D.

Каталог фиксирует SHA проверенных LeRobot v2.1 snapshots. Изменения upstream main
не меняют формат существующего импортера. Источники публикуются под MIT; ссылки
на карточки и лицензию есть в интерфейсе. Актуальное описание общего формата:
[LeRobotDataset](https://huggingface.co/docs/lerobot/lerobot-dataset-v3).
Импортер Studio намеренно использует проверенный v2.1 per-episode layout, не
предполагает совместимость с v3 и не исполняет код из dataset repo.

## Как пользоваться

1. Выберите набор и диапазон эпизодов. Начните с 2–5 эпизодов и 32/64 px.
2. Укажите предел кадров, долю validation и seed. Скачиваются только parquet и
   видео выбранных эпизодов и камеры. Ограничение кадров не уменьшает размер
   исходного видео: оно загружается целиком, PNG извлекаются до выбранного предела.
3. Нажмите **Скачать и подготовить**. Интерфейс показывает текущий файл, этап и число
   подготовленных эпизодов/кадров. Процесс выполняется отдельно от API, без GPU.
   Можно остановить задачу; исходные HF файлы сохраняются в кэше для повтора.
4. В локальной библиотеке откройте **Предпросмотр**. Первые четыре кадра показаны
   рядом с действиями; состояния, награды и dones доступны ниже.
5. Нажмите **Использовать для обучения**. Студия перенесёт train/validation paths,
   action/state dimensions, тип действий, image size и sequence length в обучение.
   Затем выполните обычную проверку данных/ресурсов и запустите trainer.

Подготовленные наборы лежат в `<ML workspace>/datasets/world_models/worlddata_*/`:
`manifest.json`, `train.jsonl`, `validation.jsonl`, `frames/episode_*/`. Manifest
сохраняет источник, SHA, seed, FPS и параметры преобразования. Готовый каталог
появляется атомарно только после успешной подготовки всех эпизодов. Временные папки
скрыты и удаляются при штатной ошибке или остановке через UI. После аварийного
завершения процесса остатки `.worlddata_*.partial` могут остаться на диске, но не
попадают в библиотеку. Файлы datasets уже исключены из Git и Vite watching.

## Выравнивание и разделение

LeRobot row t задаёт observation/state t и action t. Для Studio сохраняем кадры
0…N−1 и действия 0…N−2. У последней строки нет наблюдаемого successor — её action,
reward и done отбрасываются, последний кадр не дублируется. Обрыву из-за max_frames
не приписывается искусственный terminal. Настоящий ранний terminal ограничивает
эпизод; проверяются последовательные frame indices, timestamp spacing и video FPS.
Числа обязаны быть конечными, формы действий/состояний — соответствовать каталогу.

Разделение детерминировано seed и выполняется по целым эпизодам, минимум один
эпизод в train и validation. Пути кадров и episode IDs у splits не пересекаются.
Нормализация остаётся частью trainer и вычисляется по train. Отсутствующие rewards
или dones не заменяются выдуманной разметкой: соответствующие loss masks выключены.
Один JSONL-эпизод содержит T действий и T+1 кадров. Кадры приводятся к квадратному
RGB нужного размера, действия и состояния сохраняются в исходной шкале.

Подготовка поддерживает Native Latent GRU и RSSM. Это не интеграция датасетов с
pretrained DIAMOND/Cosmos training и не оценка качества большого world model.
Собственные совместимые JSONL по-прежнему можно указать в форме обучения.

## Зависимости и проверка

Подготовка использует Python backend, `huggingface_hub`, `pyarrow`, Pillow,
`imageio` и `imageio-ffmpeg`. LeRobot, TorchCodec и отдельная world/GPU-venv для
импортера не нужны. Video-decoder зависимости включены в backend requirements и
Native installer. Старое окружение при отсутствии этих пакетов нужно обновить
через Install / repair Native или установить backend requirements в используемый
Python. Готовность окружения обучения проверяется отдельно.

API: `/api/world-models/datasets/{catalog,local,jobs,prepare}`,
`POST /datasets/jobs/{id}/stop`, `GET /datasets/{id}/preview`.
Воркеры контролируются существующим process supervisor, переживают повторное
подключение UI и останавливаются при завершении backend. Подготовка одного набора
не отображается как запуск обучения world model.

```bash
python -m pytest backend/tests/test_world_datasets.py backend/tests/test_world_models.py -q
npm test -- src/test/world-datasets.test.tsx src/test/pages.smoke.test.tsx
npm run typecheck
```

Проверено реальное скачивание первых двух эпизодов каждого набора, преобразование
восемью кадрами на эпизод, независимые splits и по два optimizer steps с validation
на Latent GRU и RSSM для каждого набора: шесть коротких CPU-прогонов. Через собранный
UI дополнительно проверены подготовка PushT, PNG preview и передача конфигурации
в обучение, preflight, два шага CPU-обучения и экспорт итоговой модели. Эти smoke checks
проверяют исполнимость, а не качество обученной модели.
