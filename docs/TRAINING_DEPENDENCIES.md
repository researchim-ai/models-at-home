# Одно окружение Studio

Все встроенные workers используют Python запущенного backend: LLM, VLM, VLA, diffusion, world models, notebooks, анализ и benchmarking. Native и Cosmos setup устанавливают один профиль в одно управляемое окружение. Вручную используется одна `.venv`, без `--system-site-packages`. Старые feature-env больше не обнаруживаются автоматически. Явные `MAH_*_PYTHON` оставлены для продвинутых настроек; для одного окружения не задавайте их.

## Установка

Python 3.12, из корня репозитория. Linux/NVIDIA:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
.venv/bin/python -m pip install -c backend/constraints/unified-core.txt -r backend/requirements-unified.txt -r backend/requirements-dev.txt -e ./models-at-home
.venv/bin/python -m pip check
npm run dev
```

На Windows используйте `py -3.12 -m venv .venv` и `.venv\Scripts\python.exe`. Для CPU выбирайте официальный CPU index PyTorch. Проверка реального обучения этого набора выполнена на Linux/Python 3.12/RTX 3090; Windows, macOS, чистый Docker build и все аппаратные конфигурации этим не подтверждаются. GPU-only ускорители доступны по возможностям платформы. Системные драйверы, FFmpeg и контейнерный движок не являются вторым Python-окружением.

`backend/requirements-unified.txt` — единственная декларация полного профиля. Прежние requirements-native/vlm/lerobot/openvla/world/diffusion служат совместимыми входами к нему. `backend/constraints/unified-core.txt` защищает ML/API-версии при установке дополнительных SDK. SDK устанавливаются в текущий Python; несовместимый набор должен завершиться ошибкой resolver, а не заменить Torch/Transformers незаметно.

## Согласованные версии

Torch 2.9.1 / torchvision 0.24.1; Transformers 5.17.0; PEFT 0.22.0; Accelerate 1.16.0; Unsloth и Zoo 2026.11.12; TRL 1.15.0; Liger 0.8.5; Diffusers 0.43.0; datasets 4.8.5; bitsandbytes 0.50.2; LeRobot 0.7.0; timm 1.0.31. NumPy ограничен веткой 2.0–2.2, protobuf — ниже 6 для совместимости benchmark/logging. Это совместимый набор, а не независимые последние релизы каждого пакета.

LeRobot устанавливается без конфликтующих upstream Transformers extras; нужные зависимости ACT/SmolVLA/PI0 объявлены явно. OpenVLA использует локальный MIT-порт официальной архитектуры под новый Transformers/timm, с сохранением имён тензоров; источник и изменения находятся в `backend/vendor/openvla/UPSTREAM.txt`. Полноразмерный pretrained OpenVLA этим не сертифицирован.

GEM 0.1.0 требует несовместимый с Hydra вариант ANTLR и ошибочно исключает Python 3.12 patch releases. Установщик строит проверяемый derivative wheel `0.1.0+mah.1`: исправляет только метаданные, использует поддерживаемый Math-Verify ANTLR 4.9.3, проверяет SHA256 исходника и пересоздаёт RECORD. Исходный Python-код и лицензия сохраняются. Реальная игра GuessTheNumber проверена. Docker/VM/внешние env-сервисы остаются частью исполнения соответствующих задач.

τ-bench pinned text harness также собран как явно отмеченный `2.0.0+mah.1`: изменён только диапазон litellm, совместимый с Harbor. Оригинальный checkout сохраняется, build-копия содержит `STUDIO_PATCH.json`; voice extras не заявлены. OpenEnv обновлён до 0.15.0 для общего FastMCP 4; ARC SDK требует Pillow 13.0.0.

Обе зависимости OpenCV (обычная для Cosmos guardrail и headless для LeRobot) закреплены на одной версии 4.12.0.88, поскольку предоставляют общий модуль cv2. Не обновляйте и не удаляйте одну из них отдельно; используйте repair полного профиля. TorchAO 0.15 соответствует Torch 2.9; интеграция квантования PEFT/TorchAO требует более новый TorchAO и не заявляется. QLoRA использует bitsandbytes. FlashAttention/vLLM старого Torch не переносятся; используются SDPA и проверяемые kernels.

## Проверки и границы

[Отчёт единого окружения](unified-runtime-validation-2026-11-29.json) содержит выполненные проверки. Smoke-тесты используют маленькие реальные архитектуры и локальные данные: они подтверждают вычисление loss, обновление весов, экспорт, загрузку и поддерживаемое возобновление. Это не оценка качества больших pretrained-моделей, длительного обучения или multi-GPU.

Примеры повторения:

```bash
.venv/bin/python -m pytest backend/tests -q
.venv/bin/python scripts/smoke-training.py --cpu --architecture home
.venv/bin/python scripts/smoke-diffusion.py
.venv/bin/python scripts/smoke-native-text-resume.py --backend unsloth --method qlora --precision fp16 --check-budget --result /tmp/grpo.json
.venv/bin/python scripts/smoke-vlm.py --backend unsloth --stage vlm_grpo --algorithm sdpo --method lora --verify-resume --result /tmp/vlm.json
```

После обновления перезапустите backend. Старые среды сохранены как backup; они не выбираются автоматически. Exact resume старого checkpoint может требовать старых версий: обновление runtime не делает такой checkpoint автоматически совместимым. Отчёты `training-dependencies-validation-*` и `active-runtime-validation-*` описывают предыдущую проверку с несколькими окружениями и являются историческими.

Официальные зависимости: [Unsloth](https://pypi.org/pypi/unsloth/2026.11.12/json), [Liger](https://pypi.org/project/liger-kernel/0.8.5/), [TorchAO](https://github.com/pytorch/ao/issues/2919).
