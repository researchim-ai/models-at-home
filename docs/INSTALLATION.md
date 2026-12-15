# Установка и восстановление окружения

Кнопки установки доступны в Settings и на экране ошибки запуска backend. Они работают
через Electron IPC, поэтому уже работающий Python/API для установки не требуется.
В браузерном режиме Electron-установщик недоступен.

## Native: Python устанавливает студия

1. Выберите Native. Если подходящего окружения студии нет, установка начнётся автоматически
   с сохранённым профилем (по умолчанию CPU). Для ручной переустановки выберите профиль: CPU / Apple Silicon MPS либо NVIDIA CUDA 12.8.
2. Нажмите **Установить / восстановить и запустить**.
3. Следите за стадией и журналом. Первый запуск скачивает Python и пакеты; требуется интернет.
4. После проверки импортов и настоящего backward студия переключается на Native и запускает API.

Установщик скачивает официальный uv 0.9.13 wheel с PyPI, сверяет SHA256 с закреплённым
хешем и извлекает бинарник силами Node.js. Затем uv скачивает managed CPython 3.12
из python-build-standalone и создаёт чистое venv. Системный Python для этого не нужен.
Никакие shell install scripts не выполняются; system Python, глобальный PATH, Conda
и Windows registry не изменяются.

Поддерживаемые targets установщика: Linux x64/arm64, Windows x64, macOS arm64.
Для других платформ задайте собственный совместимый `MAH_PYTHON`. NVIDIA-профиль
предназначен для Linux/Windows x64 и требует уже установленного совместимого драйвера.
Наличие драйвера не заменяется установкой Python-пакетов.

### Что устанавливается

Базовый PyTorch 2.9.1 + torchvision 0.24.1 из официального CPU/cu128 index (на macOS —
PyPI), Transformers 4.57.3, Accelerate, Datasets, PEFT, NumPy, SciPy, pandas,
scikit-learn 1.6.1, API, Jupyter kernel, Matplotlib и Diffusers 0.35.2 для Diffusion Studio. Полный список:
`backend/requirements-native.txt`. Unsloth, отдельные Transformers stacks для VLM,
OpenVLA/LeRobot и foundation world models устанавливаются по отдельным руководствам.

Native-профиль CPU подтверждён полным скачиванием Python, установкой свежего окружения,
импортами и реальным backward. Профили CUDA и другие ОС требуют проверки на соответствующих
устройствах; их доступность в UI сама по себе не является результатом аппаратного теста.

### Пути и повторная установка

Точный абсолютный путь показан в интерфейсе. Тяжёлое окружение отделено от настроек:

- **Windows x64:** `%LOCALAPPDATA%\models-at-home-studio\runtimes`. Если переменная
  не задана, используется `<home>\AppData\Local\models-at-home-studio\runtimes`.
  Это пользовательская папка, вне Program Files и Roaming AppData.
- **Linux:** `$XDG_DATA_HOME/models-at-home-studio/runtimes`; если XDG_DATA_HOME не задан
  или относительный, `~/.local/share/models-at-home-studio/runtimes`.
- **macOS:** `runtimes/` внутри Electron userData.

Python хранится в `python/`; venv — в `envs/n-<id>/`. Запускается точный абсолютный
путь `Scripts\python.exe` на Windows или `bin/python` на Linux. Активация через shell
и наличие `python` в PATH не требуются. Короткие имена окружений и собственная tmp-папка
снижают глубину путей Windows. Пробелы и Unicode передаются отдельными аргументами процесса;
включён UTF-8 mode.

Ранее установленный runtime в `userData/runtimes` продолжает обнаруживаться как fallback:
студия не перемещает venv, потому что абсолютные ссылки внутри него могут сломаться.
Новые установки выполняются по новым путям. Профиль CPU/CUDA сохраняется между запусками.
При Native используются managed runtime или локальное `.venv`; иначе создаётся чистое
окружение, без обращения к Windows Store alias. Явный `MAH_PYTHON` сохраняет приоритет:
если он сломан, уберите переопределение или запустите ручную установку из UI.

Внутри находятся `tools/` (uv), `python/` (managed CPython), `cache/` (пакеты), `envs/`
(версионные окружения), `active.json` (проверенный активный interpreter) и `install.log`.
Пакет runtime собирается во временной собственной папке `sources/`: ресурсы установленного
приложения могут быть read-only. Рабочие модели и datasets сюда не копируются.

Установка создаёт новый venv. Маркер активного окружения обновляется только после успешной
проверки. Неуспешный кандидат удаляется; предыдущее рабочее окружение остаётся. Отмена
прерывает дочерние процессы и загрузку. Повторная попытка использует скачанный cache.
Старые успешные окружения не удаляются автоматически; при ручной очистке не удаляйте
окружение, указанное в `active.json`, и сначала закройте студию.

Минимальная проверка диска: 5 GiB для CPU, 15 GiB для CUDA. Для моделей и датасетов
потребуется отдельное место; это не оценка VRAM и не гарантия, что любая модель поместится.

### Ошибка numpy.dtype size changed

Это несовместимость NumPy с бинарным расширением, например старым scikit-learn.
Нажмите **Установить / восстановить и запустить**, чтобы создать чистое окружение с
согласованными зависимостями. В частности, scikit-learn 1.2.2 рядом с NumPy 2 не подходит
для проверяемого здесь stack. [Описание NumPy](https://numpy.org/doc/stable/user/troubleshooting-importerror.html#downstream-importerror-attributeerror-or-c-api-abi-incompatibility).

При ручной настройке используйте отдельное venv и `backend/requirements-native.txt`.
Не переключайте NumPy произвольно в общем Conda-окружении: оно может обслуживать другие
проекты. Если задан `MAH_PYTHON`, следующий запуск приложения снова использует его;
обновите/уберите переопределение, чтобы использовать managed environment.

## Docker

Сама студия не устанавливает Docker Engine/Desktop и его системные службы.
Кнопка **Установить Docker** открывает официальную инструкцию. Установите и запустите
Docker, затем нажмите **Проверить Docker**. На Linux нужны права доступа к daemon;
для NVIDIA дополнительно требуется корректный NVIDIA Container Toolkit.

**Подготовить и запустить Docker** проверяет образ, при необходимости собирает base
ML image и текущий API layer, затем запускает контейнер. UI показывает build log.
Отдельный флаг включает NVIDIA GPU passthrough. Образ маркируется backend-schema:
старый Streamlit image с тем же tag не считается готовым Electron API backend.

Сборка base image может быть большой и долгой, требует сети и диска. Контейнерные
процессы не используют Native venv. В Auto уже готовый совместимый Docker-образ пробуется первым;
при его отсутствии/неудаче используется локальный Python. Большая Docker-сборка начинается
при явном выборе Docker или кнопке подготовки, а не блокирует первый Auto-запуск. Данные контейнера сохраняются в workspace.

## Проверка разработки

`npm run typecheck`, `npm test`. Полный сетевой smoke Native:

```bash
MAH_SETUP_SMOKE=1 npx vitest run src/test/native-setup.test.ts
```

Он создаёт окружение в `<system temp>/mah setup проверка/runtime` (либо MAH_SETUP_SMOKE_ROOT),
скачивает Python и PyTorch CPU, проверяет ML imports/backward и active marker, затем запускает API и выполняет
ноутбук, проверяя совпадение его sys.executable с установленным Python. Для обычных
unit tests этот большой сетевой тест пропускается. Остальные тесты проверяют hash,
platform/profile guards, корректность путей, отмену, сохранение предыдущего marker,
IPC-вызов кнопки, retry и порядок Docker build/start.

В текущей проверке Docker подтверждён запуском актуального API layer поверх уже
имеющегося ML image и HTTP health=200. Полная холодная сборка большого CUDA base image
в этом прогоне не повторялась. Windows/macOS и CUDA-профиль аппаратно не тестировались.

## Windows/Linux CI

`.github/workflows/native-setup.yml` выполняет большой CPU smoke на Windows и Linux.
Он не использует setup-python; проверка требует, чтобы `sys.base_prefix` находился в
скачанном managed Python. В пути установки специально есть пробелы и кириллица.
Проверяются настоящий HTTP health и выполнение ячейки через ядро проекта. Запускается
при соответствующих pull request изменениях или вручную через workflow_dispatch.
Добавление workflow само по себе не означает, что удалённый Windows runner уже прошёл:
результат нужно смотреть в GitHub Actions после push/запуска.


### Optional Cosmos runtime

The Cosmos card in World Models provides a separate Native installer with progress
and cancellation. It uses its own managed Python/CUDA environment under
`runtimes/cosmos`, leaving the API runtime intact. Installation verifies a tiny
Cosmos forward and publishes a worker-only interpreter pointer. See
[Cosmos setup and Hugging Face access](WORLD_FOUNDATION_MODELS.md). Docker and
explicit `MAH_WORLD_PYTHON` configurations remain separately managed.

## Диагностика после установки

Откройте **Настройки → Диагностика и хранилище → Проверить систему**.
Студия проверит импорты и выполнит один шаг AdamW в отдельном процессе.
Если PyTorch видит CUDA, проверка использует первую доступную карту.
При нехватке памяти остановите другие задачи и повторите тест. Положительный
результат на CPU подтверждает только работу CPU.

Кнопка **Скачать отчёт** сохраняет версии, суммарные размеры папок и результат
проверки. Содержимое датасетов, пути, токены и журналы в JSON не входят.
Обход ограничен по времени и числу файлов. Данные вне рабочей папки не учитываются.

В разделе About можно проверить опубликованные версии на GitHub. Запрос отправляется
только при нажатии кнопки. Обновление скачивается и устанавливается вручную.
Перед сменой версии сохраните текущую работу и сделайте резервную копию своего workspace.

### Переход со старого Docker-контейнера

При наличии результатов JEPA и других экспериментов в старом слое Docker студия
остановит замену контейнера. Сохраните его под другим именем через Docker Desktop.
Скопируйте указанные папки из /app в отдельную резервную директорию через docker cp.
Сверьте содержимое перед объединением с рабочей папкой. В новой версии результаты
JEPA, серии, корзина и кэш Hugging Face хранятся на диске хоста.
