# Native GRPO для LLM

В Studio LLM GRPO на одной GPU использует собственные objective из
`homellm.training.rl.loss`. Unsloth отвечает за загрузку модели и её kernels.
Сам цикл обновления, награды, clipping, KL, checkpoint и resume находятся
в native text engine Studio. TRL остаётся зависимостью пакета Unsloth;
TRL Trainer и его GRPO loss в этом пути не используются.

## Как работать

1. На странице LLM выберите GRPO, скачанную модель и JSONL с заданиями и ответами.
2. Выберите Models at Home либо Unsloth. Доступны Full, LoRA и QLoRA; Unsloth и
   QLoRA требуют совместимого CUDA-окружения. Обычный Full/LoRA также работает на CPU.
3. Настройте группу ответов, prompt batch, train batch, gradient accumulation и
   два ограничения: число optimizer steps и максимальное число сгенерированных групп.
4. После остановки откройте запуск в истории. Для нового native запуска доступно
   продолжение с последнего полного checkpoint. Укажите **общее** новое число шагов.
   Если закончился бюджет генерации, увеличьте также **общий** бюджет промптов.
   Уже обработанные промпты входят в этот лимит.

`MAH_LLM_PYTHON` выбирает отдельный Python для LLM-воркеров. Без этого override
Unsloth использует выбранный VLM runtime (`MAH_VLM_PYTHON` / `.venv-vlm`).
Изменение переменной окружения требует перезапуска backend.

## Алгоритмы и данные

GRPO, Dr.GRPO, DAPO и SDPO используют те же native классы objective и advantages,
что и VLM. DAPO фильтрует постоянные группы, ограничивает добор и применяет
native overlong penalty. SDPO использует успешный сгенерированный ответ как
демонстрацию в teacher reprompt и считает selected-token distillation.
EMA teacher, full-logit и top-k варианты в этом transport не реализованы;
соответствующие настройки отклоняются явно. Для SDPO нужно оставить место
в контексте для вопроса, демонстрации и completion.

Простой формат JSONL:

```json
{"prompt":"What is 6 × 7?","answer":"42"}
```

Поддерживаются также `question`/`instruction` и `output`/`response`, а для
разговоров — `messages` с последним непустым ответом assistant. Последний ответ
удаляется из rollout prompt и передаётся только reward. Изображения требуют VLM.

Exact match проверяет итоговую строку. Math reward ожидает численный ответ
в `<answer>...</answer>`, Format — reasoning/answer теги. Инструкцию о формате
задавайте в system-сообщении датасета. Для своих наград API принимает
`grpo_reward_fn="custom"` и `grpo_reward_rules` в формате Reward Designer.
Само наличие metadata не задаёт reward-функцию.

Prompt batch определяет число групп, генерируемых за один сбор rollouts.
Train batch × accumulation задаёт число completions на optimizer update.
Оставшиеся completions сохраняются для следующих обновлений. При постоянных
наградах engine показывает предупреждение о нулевом reward advantage. Backward проходит
по отдельным последовательностям с общей нормировкой обновления: это ограничивает
пиковую память, но не является throughput-бенчмарком batch-forward.
Native GRPO отключает dropout и не использует Liger fused CE; соответствующие
неактивные controls отражены в интерфейсе. Оптимизации Unsloth относятся к модели.

`grpo_max_prompts` — жёсткий бюджет генерации, включая отфильтрованные DAPO группы.
При его исчерпании обучение может завершиться раньше `max_steps` с отдельным
`stop_reason`. Продолжение без нового обновления не выдаётся за успешный запуск.

## Что сохраняется

Формат `homellm_text_native_v1`, `llm_grpo_worker_version=1`:

- модель либо PEFT adapter, tokenizer, optimizer, scheduler и GradScaler;
- optimizer step, порядок и позиция в данных, успешные SDPO демонстрации;
- ещё не использованные completions, old log probabilities, reference probabilities,
  advantages и исходные токены prompt;
- RNG Python, NumPy, Torch CPU и CUDA;
- fingerprint настроек, локальных файлов модели/tokenizer, полного JSONL и версий runtime.

Связанные embedding/lm_head восстанавливаются с учётом alias, который HF
safetensors может не хранить дважды. Отсутствие независимого веса остаётся ошибкой.

Checkpoint сначала пишется в `.incomplete`, затем публикуется атомарно.
Resume пропускает незавершённые или повреждённые snapshots. Legacy/TRL и VLM
checkpoints не загружаются как native text optimizer state.

При одинаковом исходном плане resume должен повторять непрерывное обучение.
Расширение плана меняет горизонт LR при `scheduler_resync_on_resume=true`.
При `false` сохраняется исходный горизонт; уже затухший LR может остаться нулевым.
Это отдельный сценарий, который нельзя сравнивать с другим планом как побитовую реплику.

FP16 использует FP32 master gradients и GradScaler. При overflow повторяется то
же обновление с меньшим scale; счётчик optimizer/LR и rollout queue не расходуются.
Число повторов ограничено. BF16 и Float32 не скрывают нечисловые градиенты.

Во время обучения экспорт не удаляет живые LoRA adapters. Для обычной LoRA можно
собрать merged CPU snapshot. QLoRA сохраняет adapter; dequantized merge — отдельная
операция. Большие merged snapshots требуют дополнительной RAM и диска.

## Границы совместимости

Новый transport рассчитан на одну выбранную GPU или CPU. Обычный distributed GRPO
и pure-FP16 сохраняют прежний native compatibility path (`worker_version=0`),
без нового resume. Unsloth GRPO в этих режимах отклоняется. Исторический standalone
legacy CLI не является новым Studio worker.

Проверки ниже используют маленькие random Qwen3 и синтетическую награду.
Это проверка механики, а не качества pretrained-модели и не сертификация всех
моделей, операционных систем и multi-GPU режимов.

## Повторить проверку

```bash
.venv/bin/python scripts/smoke-native-text-resume.py --cpu --check-budget --check-scheduler
/path/to/unsloth/python scripts/smoke-native-text-resume.py --backend unsloth
/path/to/unsloth/python scripts/smoke-native-text-resume.py --backend unsloth --method qlora
/path/to/unsloth/python scripts/smoke-native-text-resume.py --backend unsloth --algorithm sdpo
/path/to/unsloth/python scripts/smoke-native-text-resume.py --backend unsloth --method full --precision fp16
```

GPU smoke использует физическую GPU 1. На однокарточной машине измените `gpu_ids`
и `CUDA_VISIBLE_DEVICES` в smoke на 0. Это не настройки пользовательского обучения.
Проверка сравнивает веса, optimizer/scheduler/scaler, RNG и pending rollouts,
генерирует новые ответы после resume и проверяет API continue 2→4.

Машинные результаты: [native text GRPO validation](native-text-grpo-validation-2026-11-29.json).
