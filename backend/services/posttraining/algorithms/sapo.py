"""Soft Adaptive Policy Optimization, equations 5–6. https://arxiv.org/abs/2511.20347"""

from ..contract import Guide, Objective, ResponseLoss, Scalar


class SAPOLoss(ResponseLoss):
    def surrogate(self, delta, advantage, mask):
        import torch
        from homellm.training.rl.loss import masked_mean

        # Section 5.1. The factor 4/tau gives unit derivative at ratio = 1.
        params = self.rl.policy_params
        tau = torch.where(advantage > 0, params['tau_positive'], params['tau_negative'])
        ratio = delta.clamp(-20, 20).exp()
        gate = (tau * (ratio - 1)).sigmoid() * (4 / tau)
        return masked_mean(-advantage * gate, mask, dim=-1)


POLICY = Objective(
    'sapo',
    'SAPO',
    'Smoothly attenuate large token updates. Default gate temperatures are 1.0 for positive and 1.05 for negative advantages.',
    'Плавно ослабляет большие обновления отдельных токенов. По умолчанию температура сглаживания для положительных преимуществ равна 1, для отрицательных — 1.05.',
    loss_factory=SAPOLoss,
    example_ru='При отношении вероятностей 1 производная сглаживающей функции равна 1. Чем дальше отношение от 1, тем слабее сигнал.',
    paper='2511.20347',
    clipping='smooth',
    parameters=(
        Scalar('tau_positive', 'τ · positive advantages', 'τ · положительные преимущества', 1., .05, 5., .05),
        Scalar('tau_negative', 'τ · negative advantages', 'τ · отрицательные преимущества', 1.05, .05, 5., .05),
    ),
    guide=Guide(
        formula='g(ρ) = 4 σ(τ(ρ − 1)) / τ',
        use=('Compare smooth attenuation with hard GRPO clipping. ρ is the ratio of new to old token probability.',
             'Для сравнения плавного ослабления градиента с жёстким ограничением GRPO. ρ обозначает отношение новой вероятности токена к старой.'),
        experiment=('Compare slopes at ρ = 1 and ρ = 5. The first derivative at 1 equals 1.',
                    'Сравните наклон при ρ = 1 и ρ = 5. В первой точке производная равна 1.'),
        diagnostic=('Sampling temperature changes response selection. Adjust the two gates separately and inspect gradients.',
                    'Температура генерации меняет выбор ответов. Меняйте коэффициенты сглаживания отдельно и смотрите на градиенты.'),
    ),
)
