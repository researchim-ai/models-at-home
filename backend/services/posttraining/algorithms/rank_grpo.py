from ..contract import Guide, Objective


def rank_advantage(rewards, rl):
    """Mean pairwise win margin in [-1,1]. Equal rewards contribute zero."""
    import torch
    if rewards.shape[-1] < 2:
        raise ValueError('Rank advantages need at least two completions')
    wins = torch.sign(rewards.unsqueeze(-1) - rewards.unsqueeze(-2))
    return wins.sum(dim=-1) / (rewards.shape[-1] - 1)


POLICY = Objective(
    'rank_grpo', 'Rank GRPO', 'Experimental. Compare each response with its peers. Ties score zero.',
    'Экспериментальный вариант. Сравнивает каждый ответ с остальными. Ничья даёт ноль.',
    advantage=rank_advantage,
    example_ru=('Измените оценки одного промпта в rewards. Каждое сравнение даёт +1, 0 или −1. '
                'Например, для [0, 1, 1, 3] результат равен [−1, 0, 0, 1].'),
    guide=Guide(
        formula='Aᵢ = Σⱼ sign(rᵢ − rⱼ) / (G − 1)',
        use=('For reliable ordering with unreliable score distances. Experimental Studio method.',
             'Для оценок, которым можно доверять как порядку, но трудно сравнивать по величине. Экспериментальный метод студии.'),
        experiment=('Change 3 to 300 in [0, 1, 1, 3]. Advantages remain [−1, 0, 0, 1].',
                    'Замените 3 на 300 в [0, 1, 1, 3]. Преимущества останутся [−1, 0, 0, 1].'),
        diagnostic=('Frequent ties weaken the signal. Check for rounding before ranking.',
                    'Много ничьих ослабляют сигнал. Проверьте округление наград до ранжирования.'),
    ),
)
