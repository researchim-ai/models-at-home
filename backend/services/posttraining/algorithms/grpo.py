from ..contract import Guide, Objective

POLICY = Objective(
    'grpo', 'GRPO', 'Center rewards and normalize by group deviation.',
    'Центрирует награды и делит на стандартное отклонение группы.',
    example_ru='Для наград [0, 1, 2] преимущества равны [−1, 0, 1]. Умножьте награды на 10 и сравните результат.',
    example_rewards=(0.0, 1.0, 2.0),
    lookup=True, prefetch=True,
    guide=Guide(
        formula='Aᵢ = (rᵢ − mean(r)) / std(r)',
        use=('Start here if answers are verifiable and the model sometimes succeeds.',
             'Начните здесь, если правильность ответа можно проверить и модель иногда уже решает задачу.'),
        experiment=('Rewards [0, 1, 2] give advantages [−1, 0, 1]. Multiply all scores by ten and compare.',
                    'Для наград [0, 1, 2] преимущества равны [−1, 0, 1]. Умножьте награды на 10 и сравните результат.'),
        diagnostic=('Tied groups give zero advantages. Test the scorer on a correct and an incorrect answer.',
                    'При одинаковых оценках все преимущества нулевые. Проверьте функцию награды на правильном и ошибочном ответах.'),
    ),
)
