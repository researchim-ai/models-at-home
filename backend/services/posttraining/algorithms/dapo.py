from ..contract import Guide, Objective

POLICY = Objective(
    'dapo', 'DAPO', 'Dynamic sampling, asymmetric clipping and token reduction.',
    'Пересобирает группы, использует асимметричное ограничение и усреднение по токенам.', 'dapo', clip_high=0.28,
    example_ru='Сравните вклад ответов из 10 и 90 токенов. При одинаковой потере на токен второй даст 90% суммы.',
    guide=Guide(
        formula='L = Σ Lₜ / Σ maskₜ',
        use=('Use for uneven response lengths and frequent tied groups. Each active token carries equal weight.',
             'Для ответов разной длины и задач, где часто получаются группы без разброса наград. Каждый активный токен имеет одинаковый вес.'),
        experiment=('Compare 10 and 90 tokens. With the same loss per token, the longer answer contributes 90% of the total.',
                    'Сравните вклад ответов из 10 и 90 токенов. При одинаковой потере на токен второй даст 90% суммы.'),
        diagnostic=('If filtered groups rise, inspect task difficulty. Resampling consumes tokens.',
                    'Если растёт число отфильтрованных групп, проверьте сложность задач. Повторный отбор расходует токены.'),
    ),
)
