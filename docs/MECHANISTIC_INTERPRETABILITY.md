# Механистическая интерпретируемость / Mechanistic interpretability

В студии откройте **Ноутбуки → Подборка → Механистическая интерпретируемость**.
Семь учебных разборов доступны на русском и английском (14 файлов). Каждый содержит
ссылку на статью, объяснение метода, таблицу обозначений и форм тензоров, вывод
формул, числовую проверку, несколько экспериментов, задания и пояснения к ответам.
Код работает локально на CPU; скачивание моделей и датасетов не требуется.

## Что уже можно изучать

1. **Residual stream, QK и OV.** [Elhage et al., 2021 — A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html).
   Сравниваем обычный attention forward с token-space QK/OV, раскладываем logits
   на вклады и проверяем, почему нельзя отдельно нормализовать каждое слагаемое.
   Матрицы заданы явно; direct attribution отделяется от эффекта ablation.
2. **Induction heads.** [Olsson et al., 2022 — In-context Learning and Induction Heads](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html).
   Собираем известную схему previous-token + matching head: после A B C D A она
   копирует B. Удаляем нужный механизм, меняем словарь, проверяем отсутствие повторов.
   Это сконструированная схема, а не обнаружение induction heads в pretrained LLM.
3. **Tuned lens.** [Belrose et al., 2023 — Eliciting Latent Predictions from Transformers with the Tuned Lens](https://arxiv.org/abs/2303.08112).
   Обучаем affine translator к замороженному синтетическому teacher и измеряем KL
   на отложенных данных. Отдельный пример показывает: признак можно прочитать,
   хотя teacher его не использует. Декодирование не устанавливает причинность.
4. **Activation patching.** [Wang et al., 2022 — Interpretability in the Wild](https://arxiv.org/abs/2211.00593),
   дополнительно [ROME causal tracing](https://rome.baulab.info/).
   Обучаем маленький классификатор, сохраняем clean/corrupt активации hooks и
   восстанавливаем logit difference. Сравниваем signal patch, нерелевантный patch,
   неверный cache и zero ablation. Это известная синтетическая задача, не GPT-2 IOI.
5. **Superposition.** [Elhage et al., 2022 — Toy Models of Superposition](https://transformer-circuits.pub/2022/toy_model/index.html).
   Учим bottleneck с пятью признаками в двух измерениях при разной разреженности.
   Рисуем направления признаков, считаем пересечения и оцениваем модели на общей
   отложенной выборке с нулевым baseline. Не сравниваем потери разных распределений
   как доказательство превосходства одного представления.
6. **Sparse autoencoders.** [Bricken et al., 2023 — Towards Monosemanticity](https://transformer-circuits.pub/2023/monosemantic-features/index.html).
   Учим SAE на смеси известных разреженных источников. Нормируем decoder,
   проверяем held-out reconstruction, использование и мёртвые признаки, корреляции
   с источниками. Низкая ошибка восстановления не доказывает monosemanticity.
7. **Проверка attribution graphs.** [Ameisen et al., 2025 — Circuit Tracing](https://transformer-circuits.pub/2025/attribution-graphs/methods.html),
   дополнительно [Sundararajan et al., 2017 — Integrated Gradients](https://arxiv.org/abs/1703.01365).
   На известной нелинейной функции сравниваем локальный gradient, конечное
   вмешательство и integrated gradients. Проверяем completeness и избыточные пути:
   одиночные ablations могут скрыть совместный эффект. Это урок о проверке
   атрибуций, не реализация cross-layer transcoders или полного Circuit Tracing.

Читайте по порядку 1–4, затем 5–7. Для SAE сначала пройдите superposition.
В каждом эксперименте сформулируйте ожидаемый результат до запуска, измените один
фактор и объясните расхождение. Сохраняйте личные изменения отдельной копией.
Один успешный seed проверяет учебный механизм, но не устойчивость научного вывода.

## Что стоит добавить следующим — план, ещё не реализовано

### Первый приоритет: качество эксперимента

Нужен самостоятельный урок о train/validation/test, утечках, нескольких seeds,
размере эффекта и доверительных интервалах. Практикум: сравнить два trainer на
нескольких запусках, получить bootstrap-интервал разницы и увидеть, как выбор
лучшего seed меняет вывод. Для RL полезная опора —
[Deep RL at the Edge of the Statistical Precipice](https://arxiv.org/abs/2108.13264).
Результат урока: воспроизводимый протокол сравнения, а не одна красивая кривая.

### Второй приоритет: причинные эксперименты на настоящем Transformer

Следующий шаг — адаптер локального маленького checkpoint к hooks, выбор токенов
и слоёв, clean/corrupt пары, оценка RAM/VRAM до запуска. Сначала residual patching,
потом path patching и causal scrubbing; отдельно necessity, sufficiency, дублирующие
пути и выбор baseline. Для проверки методологии:
[Towards Best Practices of Activation Patching](https://arxiv.org/abs/2309.16042)
и [How to use and interpret activation patching](https://arxiv.org/abs/2404.15255).
Нужно сравнивать результаты на отложенных примерах и показывать сырые logit
changes рядом с normalized recovery, особенно при маленьком знаменателе.

### Третий приоритет: управление признаками и multimodal grounding

Продолжить SAE уроками об interventions и steering: reconstruction fidelity,
влияние на поведение, стабильность словаря, splitting и dead features. Для VLM —
раздельно менять изображение и текст, проверять shortcuts и grounding. Для VLA и
world models — измерять эффект на целых эпизодах, проверять action/state
normalization и перенос в новые условия. Успех на одном кадре или снижение
reconstruction loss не заменяют проверку действий и rollout.

### Дальнейшие важные темы студии

- **Надёжное обучение:** mixed precision, NaN/Inf, gradient clipping, accumulation
  и корректное усреднение loss; маленький пример с намеренно сломанным шагом.
- **Данные и оценка:** contamination, дедупликация, групповые splits, calibration,
  uncertainty и OOD; показывать ограничения каждой метрики.
- **RL и reward hacking:** модель повышает reward без улучшения задачи; проверять
  независимый evaluator, KL, разнообразие rollout и расхождение train/eval rewards.
- **Системная воспроизводимость:** checkpoint resume, RNG/optimizer state,
  distributed batch semantics и сравнение full/LoRA при одинаковом бюджете.

Эти темы — предложения для расширения программы. Наличие ссылки здесь не означает,
что соответствующая интеграция или lesson уже доступны в приложении.

## Исходники и проверка / Sources and validation

Генератор: `scripts/build_interpretability_notebooks.py`; общий каркас:
`scripts/build_paper_notebooks.py`; ноутбуки:
`models-at-home/notebooks/interpretability/{ru,en}/`.

```bash
python scripts/build_interpretability_notebooks.py
python -m pytest backend/tests/test_interpretability_notebooks.py -q
npm test -- src/test/notebook-learning.test.tsx src/test/notebooks.test.tsx
```

The collection contains seven original CPU-sized teaching implementations in two
languages. They use constructed circuits, synthetic activations or small trained
models with known ground truth. Tests validate both language versions, execute
all seven unique code paths in separate kernels, check assertions and plots, and
verify catalog integration. They do not reproduce pretrained-model circuits or
paper benchmark results. Frontend tests strictly typeset all shipped formulas.
