"""GRPO with a leave-one-out baseline inspired by https://arxiv.org/abs/2402.14740."""

from ..contract import Guide, Objective


def leave_one_out(rewards, rl):
    """Reward minus the mean of the other responses, computed in linear time."""
    size = rewards.shape[-1]
    if size < 2:
        raise ValueError('Leave-one-out requires at least two responses')
    return (rewards - rewards.mean(dim=-1, keepdim=True)) * (size / (size - 1))


POLICY = Objective(
    'loo_grpo',
    'LOO-GRPO',
    'Compare each reward to the mean of its peers. Keeps GRPO token clipping and the original reward scale.',
    'Сравнивает награду с остальными ответами без деления на стандартное отклонение. Сохраняет ограничение GRPO по токенам.',
    advantage=leave_one_out,
    example_ru='Для [0, 1, 2] средние остальных ответов равны [1.5, 1, 0.5]. Преимущества равны [−1.5, 0, 1.5].',
    example_rewards=(0.0, 1.0, 2.0),
    guide=Guide(
        formula='Aᵢ = rᵢ − mean(rⱼ, j ≠ i)',
        use=('Use for partial credit when score distances matter. Requires at least two answers.',
             'Для частичных баллов, когда важно сохранить расстояния между оценками. Нужны хотя бы два ответа.'),
        experiment=('In [0, 1, 2] the last response is compared with 0.5. Its advantage is 1.5.',
                    'В группе [0, 1, 2] последний ответ сравнивается с 0.5. Его преимущество равно 1.5.'),
        diagnostic=('One extreme reward affects all peers. Inspect samples for outliers.',
                    'Одна экстремальная награда меняет оценку всех остальных. Проверьте выбросы в примерах.'),
    ),
)
