# Проверка обучения перед релизом · 29 ноября 2026

Обновление native LLM GRPO от 29 ноября: 591 backend-тест и 165 frontend-тестов
прошли, TypeScript и production-сборка проверены. После финальных правок отдельно
прошли целевые тесты и CPU-проверка восстановления расписания LR. Реальные
CPU/GPU-прогоны и ограничения описаны в [руководстве native GRPO](NATIVE_TEXT_GRPO.md)
и [машиночитаемом отчёте](native-text-grpo-validation-2026-11-29.json).

Проверяем запуск через API, настоящее обновление весов и загрузку результата.
Прохождение короткого теста не означает улучшение качества модели или поддержку
каждой комбинации модели, метода и оборудования. Машинные результаты находятся
в [отчёте](training-release-validation-2026-11-29.json).

## Исправления

- Финальное сохранение LLM больше не падает на общих embedding/lm_head весах.
- Экспорт LoRA во время SFT больше не удаляет работающие адаптеры через
  merge_and_unload. Merged snapshot строится на CPU-копиях, не меняя веса или
  идентичность параметров optimizer. Загрузка экспорта проверяется на missing/unexpected keys.
  Для QLoRA сохраняется PEFT adapter; dequantized merge — отдельная операция.
- GRPO использует выбранный локальный JSONL вместо неявного GSM8K.
- Exact match, math и format выбирают настоящую наградную функцию. Раньше
  компактное описание пресета превращалось в безусловное правило с reward=1.
- QLoRA передаёт 4-битный режим загрузки; выбранный AdamW больше не заменяется
  автоматически на bitsandbytes. Неподдерживаемые optimizer отклоняются до запуска.
- Native LLM GRPO передаёт выбранные scheduler, betas, epsilon и min_lr_ratio,
  соблюдает лимит optimizer steps и передаёт настоящие метрики
  в REST/WebSocket-монитор и сохраняет config архитектуры вместе с экспортом.
- На странице LLM добавлен выбор backend для SFT/GRPO с проверкой переключения.
- Unsloth импортируется до Transformers; ошибка импорта не запускает другой backend.
- SFT-адаптер учитывает новый API TRL: processing_class и параметры SFTConfig,
  сохраняя совместимость со старым интерфейсом. Это соответствует
  [официальному API SFTTrainer](https://huggingface.co/docs/trl/sft_trainer).
- Обычные LLM/VLM SFT используют non-reentrant gradient checkpointing: LoRA не теряет
  градиенты при замороженных embeddings.
- В [новом native text engine](NATIVE_TEXT_GRPO.md) LLM GRPO/SDPO с Unsloth и
  полноценный optimizer/RNG/rollout resume подключены. Старые checkpoint не мигрируют автоматически.
  Custom rewards доступны через API с `grpo_reward_rules`; наличие metadata в
  датасете само по себе не задаёт наградную функцию.

## Что проверено настоящими запусками

На RTX 3090 с 24 GiB прошли короткие циклы настоящих tiny Qwen3/Qwen3-VL:
обычные LLM SFT/GRPO LoRA, LLM SFT QLoRA, LLM Unsloth SFT/GRPO LoRA и QLoRA;
обычные VLM SFT Full/LoRA и GRPO LoRA/QLoRA; VLM Unsloth SFT LoRA и GRPO
LoRA/QLoRA. Проверяются изменение весов, конечный loss и экспорт. Для VLM
проверены resume 2→4 и image inference; обычный GRPO LoRA дополнительно
побитово совпал с непрерывным обучением при одинаковом плане.

Отдельно прошли CPU pretrain/SFT, продолжение обучения и inference LLM;
VLM из Model Builder с настоящими градиентами vision-части; native LLM GRPO
с настоящими rollouts, наградами и градиентами через API.

Это не обучение больших pretrained весов: новые проверки используют random tiny
архитектуры и синтетические данные. LLM GRPO smoke с Qwen3 использует явную
синтетическую награду (длины либо вхождения слова); native CPU smoke и VLM — другие toy-награды.
Изолированное GPU-окружение использовало существующие Torch/CUDA через ссылки,
поэтому этот прогон не подтверждает чистую установку зависимостей.

Итоговая регрессия: полный backend-набор — **572 passed**, frontend —
**163 passed, 1 skipped**, TypeScript и production build прошли. После последней
защиты от пустого GRPO обновления отдельно повторены тесты обучения и маршрутов.

## Как повторить

Обычные CPU-тесты не требуют скачивания весов:

```bash
.venv/bin/python scripts/smoke-training.py --cpu
.venv/bin/python scripts/smoke-llm-grpo.py
.venv/bin/python scripts/smoke-research-lab.py
```

GPU-проверки создают маленькие настоящие модели и изображения. Скрипты используют
физическую GPU 1; перед запуском на компьютере с одной картой измените `gpu_ids`
в настройках smoke на `[0]`. Это проверочные скрипты, не рекомендуемые размеры
моделей для пользовательского обучения.

```bash
.venv/bin/python scripts/smoke-vlm.py --stage vlm_sft --method lora
.venv/bin/python scripts/smoke-vlm.py --stage vlm_grpo --method lora --verify-resume
/path/to/unsloth/python scripts/smoke-llm-unsloth.py --stage sft
/path/to/unsloth/python scripts/smoke-llm-unsloth.py --stage grpo
/path/to/unsloth/python scripts/smoke-vlm.py --stage vlm_sft --method lora --backend unsloth
/path/to/unsloth/python scripts/smoke-vlm.py --stage vlm_grpo --method lora --backend unsloth
```

LLM-воркеры можно направить в отдельное окружение через `MAH_LLM_PYTHON`.
Для LLM Unsloth без этого override используется выбранный VLM runtime
(`MAH_VLM_PYTHON` или `.venv-vlm`), затем Python API как последний вариант.
Обычное LLM-обучение продолжает использовать Python API. Нужен **перезапуск
backend**, чтобы изменения переменных окружения вступили в силу.

## Что остаётся для качественного релиза

1. Короткая воспроизводимая GPU-матрица CI: LLM/VLM × SFT/GRPO × обычный/Unsloth,
   отдельно LoRA/QLoRA, FP16/BF16, остановка и восстановление после перезапуска.
   Сохранять версии и метрики, а не только успешный exit code.
2. Независимый holdout и сравнение ответов до/после. Tiny-тесты подтверждают
   механику, но не полезность обучения на реальной модели.
3. Длительный прогон на 24 GiB с реальным датасетом: расход VRAM/RAM/диска,
   отсутствие NaN, время шага, сохранение и загрузка контрольных точек.
4. Проверить native text GRPO на длительных pretrained экспериментах. Single-device
   GRPO + Unsloth уже используют своё ядро и resume; distributed compatibility path
   требует отдельной проверки и реализации полного resume.
5. Проверить установку и обучение на чистой Windows/Linux машине. Результат
   Linux-прогона в подготовленном окружении не сертифицирует установщики и все GPU.
