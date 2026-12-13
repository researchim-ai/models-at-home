from ..contract import Objective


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
)
