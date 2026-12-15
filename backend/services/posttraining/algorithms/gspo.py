"""Group Sequence Policy Optimization. https://arxiv.org/abs/2507.18071"""

from ..contract import Guide, Objective, ResponseLoss


class GSPOLoss(ResponseLoss):
    def surrogate(self, delta, advantage, mask):
        import torch
        from homellm.training.rl.loss import masked_mean

        # Geometric mean of token ratios. Clip once per response, after averaging.
        log_ratio = masked_mean(delta, mask, dim=-1)
        ratio = log_ratio.clamp(-20, 20).exp()
        clipped = ratio.clamp(1 - self.rl.clip_eps_low, 1 + self.rl.clip_eps_high)
        weight = advantage.squeeze(-1)
        return torch.maximum(-weight * ratio, -weight * clipped)


POLICY = Objective(
    'gspo',
    'GSPO',
    'Clip one length-normalized probability ratio per response. Start with scoring batch 1 in BF16.',
    'Ограничивает изменение вероятности ответа целиком с поправкой на длину. В BF16 начните с оценки по одному ответу.',
    loss_factory=GSPOLoss,
    clip_low=0.0003,
    clip_high=0.0004,
    example_ru='Для токенов с отношениями вероятностей 2 и 0.5 отношение всего ответа равно 1. Ограничение не срабатывает.',
    paper='2507.18071',
    clipping='sequence',
    guide=Guide(
        formula='ρ = exp(mean(log π_new − log π_old))',
        use=('Use for whole-answer feedback. A single probability ratio covers the response.',
             'Когда качество оценивается за весь ответ. Одно отношение вероятностей используется для всех его токенов.'),
        experiment=('Ratios 2 and 0.5 have geometric mean 1. Compare with clipping each token in GRPO.',
                    'Если отношения двух токенов равны 2 и 0.5, их геометрическое среднее равно 1. Сравните с ограничением каждого токена в GRPO.'),
        diagnostic=('Tight clipping is sensitive to rounding. In BF16 score one response at a time.',
                    'Узкие границы чувствительны к округлению. В BF16 начните с одного ответа за проход оценки.'),
    ),
)
