# Встроенные локальные world models

В **World Models → Готовые модели** есть локальная проба pretrained world models. Основной путь — DIAMOND с нейросетевыми блоками, denoiser и diffusion sampler **в репозитории Studio**, без внешнего inference-приложения. Облачная интеграция удалена.

## Что можно попробовать


**DIAMOND Atari**: pretrained Breakout и Pong, denoiser примерно 4.4M параметров, кадры 64×64, около 54 MB checkpoint на игру. Подходит для быстрой CPU-пробы. Для Breakout включён начальный screenshot; для Pong загрузите собственный. Это world-model inference: Atari ROM и эмулятор не запускаются. Первый screenshot повторяется в четыре context frames; полноценная исходная история движения при таком warm start неизвестна. Поэтому длинная траектория может отличаться от исходной игры.

Архитектуры и samplers перенесены из [официального DIAMOND](https://github.com/eloialonso/diamond), MIT Copyright (c) 2024 Eloi Alonso. Source revisions и изменения импортов записаны в [backend/vendor/diamond/NOTICE.md](../backend/vendor/diamond/NOTICE.md); оригинальная лицензия сохранена. Формулы denoising, pretrained key names и sampling сохранены. Нет зависимости от upstream pygame, Hydra launcher, внешнего repo или установленной игры.

Pretrained Atari weights: [eloialonso/diamond](https://huggingface.co/eloialonso/diamond), pinned revision `5d4abca9af6ab1b3ab1c6fc228cacb7281130f7f`. Веса загружаются по кнопке без обязательного API-ключа. После загрузки inference не обращается к сети.

Atari screenshot — атрибутированный CC BY-SA crop опубликованной DIAMOND-демонстрации. Подробности и лицензия производного изображения в [examples/world-local/ATTRIBUTION.md](../examples/world-local/ATTRIBUTION.md).

## Быстрый старт

1. Откройте «Готовые модели», выберите DIAMOND Atari.
2. Нажмите «Скачать локальные веса». Скачивается выбранная модель, не все checkpoints семейства.
3. Выберите CPU/CUDA и diffusion steps.
4. Нажмите «Загрузить модель». Начальный кадр отображается внутри Studio.
5. Нажмите «Играть», затем кликните по сцене для клавиатурного управления. Или используйте «Один шаг» и экранные кнопки.
6. «Пауза» останавливает генерацию, «Сбросить сцену» восстанавливает исходное состояние, «Освободить модель» завершает worker.

Ни одна клавиша не отправляется в ОС, внешнюю игру или робота. Действия — только conditioning tensors нейросети. Каждый шаг использует предыдущие предсказанные кадры и текущее действие; видео не воспроизводится вместо генерации. Atari использует дискретные действия выбранной игры.

Потеря фокуса окна приостанавливает autoplay и сбрасывает нажатия. Запросы шагов сериализованы: максимум один in-flight переход, без накопления очереди действий. Reset ожидает уже отправленный шаг, после чего очищает историю. Уход со страницы закрывает игровую сессию; idle timeout пять минут освобождает забытый worker. Закрытие API завершает модель. На Linux worker дополнительно получает parent-death signal.

Показываемый model FPS измеряет локальный model step и кодирование кадра; итоговая интерактивная частота также зависит от UI/HTTP. Это не обещание фиксированного realtime FPS на любом устройстве. Модель может менять детали, терять объекты, ошибаться в коллизиях и правилах игры.

## Зависимости и Python

DIAMOND и Cosmos работают в общем Python backend. Зависимости входят в [единый профиль](TRAINING_DEPENDENCIES.md), в том числе при Docker build. `.venv-world`, `.world-venv` и старый `.world-runtime.json` больше не переключают интерпретатор. `MAH_WORLD_PYTHON` — только явное advanced переопределение.

Папку snapshot можно указать в форме; DIAMOND ожидает `atari_100k/models/Breakout.pt` / `Pong.pt`. Без пути используется локальный Hub cache. Веса сначала скачиваются явной кнопкой. Docker build/GPU execution контейнера требуют отдельной проверки на целевой машине.

## Дополнительные Cosmos 3

Cosmos 3 Edge/Nano/Super сохранены как **локальные** pretrained pipelines для text/image/action-conditioned video. Они используют официальный `Cosmos3OmniPipeline` из Diffusers внутри ML worker. Для них отдельно устанавливаются `requirements-world-foundation.txt`, нужен BF16-capable CUDA GPU, память для выбранного размера и доступ Hugging Face к обязательным guardrail weights. Это дополнительный путь: DIAMOND-проба не зависит от Cosmos и этих gated весов.

Источники: [NVIDIA Cosmos](https://github.com/NVIDIA/Cosmos), [официальная Edge model card](https://huggingface.co/nvidia/Cosmos3-Edge). Для action modes используйте официальный embodiment-specific raw pose contract, а не произвольные нормализованные VLA vectors. T кратно 4, на выходе T+1 кадров. Контракты размеров проверяются до запуска.

## API и scope

Игровые сессии: `/api/world-models/play/start`, `/step`, `/reset`, `/stop`, `/status`. Сессия имеет случайный ID, запросы синхронизированы, stale ID не может остановить новую сессию. Нейросеть живёт в отдельном persistent Python process, без отдельного HTTP model server и без shell launchers.

Download / batch video / Cosmos: `/api/world-models/foundation/models`, `/preflight`, `/download`, `/generate`, `/jobs`, `/stop/{id}`, `/jobs/{id}/result`, `/jobs/{id}/video`.

Продуктовый scope этой версии — **локальная проба pretrained моделей**, download и autoregressive inference. Дообучение DIAMOND/Cosmos через Studio пока не подключено; training methods upstream сохранены в vendored denoiser, но это не замена готовому finetuning flow. Обучение наших Native GRU/RSSM и их checkpoints остаётся отдельной вкладкой.

## Проверка

```bash
.venv/bin/python scripts/smoke-local-world.py --model diamond_atari --snapshot /path/to/snapshot --device cpu --result /tmp/atari.json
```

Скрипт использует **настоящие pretrained weights**, блокирует outbound socket connections на время model operations, проверяет разные будущие кадры по действиям, точный reset/replay и сохраняет фактическое время шагов. [Отчёт](world-local-validation-2026-11-23.json).

Для собранного приложения `MAH_SMOKE_LOCAL_WORLD=1 MAH_SMOKE_DIAMOND_PATH=/path/to/snapshot` включает в desktop smoke реальную GPU загрузку, декодированный кадр, step/reset и закрытие сессии внутри Electron. Эти проверки подтверждают работоспособность локального контура, а не точность физики или игровой benchmark score.


## Заполнение формы Cosmos

Для «Текст → видео» обязательно только описание мира, например:
`A robot arm gently pushes a red cube across a wooden table. Fixed camera, natural lighting.`
Кнопка «Подставить пример описания» вставляет его в форму. Начальный кадр нужен
только для image2video и forward_dynamics; для последнего также необходимы
4k строк действий нужной размерности для выбранного embodiment. Форма проверяет
эти требования до запроса и повторяет preflight после изменения параметров.

«Веса скачаны на диск» подтверждает наличие файлов. «Проверить Cosmos» отдельно
проверяет специальное ML-окружение, CUDA/BF16 и доступ к guardrail. Отсутствующие
Diffusers/Guardrail в Python API не означают повреждение скачанных весов:
зависимости `requirements-world-foundation.txt` должны устанавливаться в отдельный
World Models Python (общий Python backend, либо явный `MAH_WORLD_PYTHON`).
Не обновляйте Transformers API-окружения ради Cosmos: для этой интеграции нужен
отдельный стек. Успешная проверка формы не заменяет успешный runtime preflight.


## Установка Cosmos из студии

В Native-режиме откройте **World Models → Готовые модели → Cosmos → Отдельное
окружение Cosmos → Установить окружение Cosmos**. Кнопка скачивает проверенный uv,
управляемый Python 3.12, PyTorch 2.9.1 / torchvision 0.24.1 CUDA 12.8 и закреплённые
Cosmos requirements. Студия показывает фазы, лог и отмену. Требуется минимум 25 GiB
свободного места, Linux/Windows x64 и NVIDIA-драйвер с поддержкой CUDA 12.8/BF16.
На других платформах установка CUDA-профиля завершится понятной ошибкой.

Окружение находится в локальных данных приложения:

- Linux: `$XDG_DATA_HOME/models-at-home-studio/runtimes/cosmos` или
  `~/.local/share/models-at-home-studio/runtimes/cosmos`.
- Windows: `%LOCALAPPDATA%\models-at-home-studio\runtimes\cosmos`.

Перед публикацией установленного Python проверяются официальный tiny Cosmos
forward, конечность результата, CUDA и BF16. Дополнительные pretrained- и guardrail
веса для этой проверки не скачиваются. Успех установки не подтверждает доступ к
закрытым весам или полную генерацию видео.

`active.json` хранится отдельно от Native API runtime. После проверки приложение
атомарно записывает `<ML workspace>/models/.world-runtime.json`, и следующий
world-model worker использует новый интерпретатор. Перезапуск backend и остановка
текущих workers для этого не нужны. API Python и системный PATH не меняются.
При ошибке/отмене предыдущий рабочий runtime сохраняется.

Явный `MAH_WORLD_PYTHON` имеет приоритет; для перехода на управляемую установку
уберите override и перезапустите приложение. В Docker эта кнопка не устанавливает
пакеты на хост: Cosmos dependencies нужно включить в контейнерный образ.

После установки форма повторяет preflight, если обязательные входы заполнены.
Для `nvidia/Cosmos-1.0-Guardrail` может потребоваться разрешить доступ в своей
Hugging Face учётной записи и войти через `hf auth login` либо передать `HF_TOKEN`
в окружение backend. Автоустановка не обходит эту проверку и не отключает guardrail.


Проверка установки 26 ноября 2026: отдельный CUDA runtime реально установлен;
проверены round-trip tiny checkpoint и CUDA/BF16 forward, а также численный
forward скачанного Cosmos Edge (3,37 млрд параметров) на RTX 3090 Ti. API Python
остался на Transformers 4.57.3 / Torch 2.7.0, обычный backward проходит. Preflight
Edge дошёл до обязательного Guardrail и получил HTTP 401; полная guarded-генерация
не выполнялась. [Подробности проверки](cosmos-runtime-validation-2026-11-26.json).
