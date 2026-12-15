from ..contract import Guide, Objective

POLICY = Objective(
    'dr_grpo', 'Dr.GRPO', 'Center rewards without scaling by group deviation.',
    'Вычитает среднюю награду без деления на стандартное отклонение.', 'drgrpo', text_kl=0.001,
    example_ru='Для [0, 0.1] получите [−0.05, 0.05]. Сравните с [0, 1] при том же лимите длины.',
    example_rewards=(0.0, 0.1),
    guide=Guide(
        formula='Aᵢ = rᵢ − mean(r)',
        use=('Use when tiny differences may be noise. This preserves reward scale and uses a fixed length divisor.',
             'Попробуйте, когда малые различия оценок отражают шум. Сохраняет масштаб награды и использует фиксированный делитель длины.'),
        experiment=('Scores [0, 0.1] yield [−0.05, 0.05]. Try [0, 1] with the same length cap.',
                    'Для [0, 0.1] получите [−0.05, 0.05]. Сравните с [0, 1] при том же лимите длины.'),
        diagnostic=('After rescaling rewards check gradient norm and KL. You may need a lower learning rate.',
                    'После смены шкалы награды сравните норму градиента и KL. Может потребоваться меньший шаг.'),
    ),
)
