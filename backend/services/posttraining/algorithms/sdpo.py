from ..contract import Guide, Objective

POLICY = Objective(
    'sdpo', 'SDPO', 'Self-distillation using a successful response as extra context.',
    'Использует успешный ответ как дополнительный контекст для самодистилляции.', 'sdpo', text_kl=0.01,
    example_ru='Сравните две группы, в одной есть ответ выше порога успеха. Проверьте число дополнительных проходов учителя.',
    guide=Guide(
        formula='L = L_GRPO + λ · L_distill',
        use=('Use when a successful solution can guide other attempts.',
             'Используйте, если удачное решение может подсказать модели, как исправить другие попытки.'),
        experiment=('Compare two groups with only one crossing the success threshold. Inspect teacher forward counts.',
                    'Сравните две группы, в одной есть ответ выше порога успеха. Проверьте число дополнительных проходов учителя.'),
        diagnostic=('If teacher forwards stay at zero, compare the threshold with reward scale. Long hints consume context.',
                    'Если учитель не вызывается, сопоставьте порог со шкалой наград. Длинные подсказки занимают контекст.'),
    ),
)
