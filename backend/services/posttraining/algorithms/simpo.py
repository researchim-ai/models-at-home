from ..contract import Guide, Objective
from ..preferences import PreferenceLoss


class SimPOLoss(PreferenceLoss):
    uses_margin = True
    beta_max = 10.0
    mean = True
    beta = 2.0
    margin = 1.0

    def pair(self, chosen, rejected):
        import torch.nn.functional as F

        gap = chosen - rejected
        return F.softplus(self.margin - self.beta * gap), gap


POLICY = Objective(
    'simpo',
    'SimPO',
    'Compare mean token log probabilities without a reference model.',
    'Сравнивает средние log p токенов. Эталонная модель не нужна.',
    loss_factory=SimPOLoss,
    paper='2405.14734',
    example_ru='Δ — разность средних логарифмов вероятностей chosen и rejected. Потери softplus(γ − βΔ) поощряют разрыв больше γ/β. Увеличьте γ и сравните градиенты.',
    guide=Guide(
        formula='L = softplus(γ − βΔ)',
        use=('For pairs without a reference model. Δ is the difference of chosen and rejected mean token log probabilities.',
             'Для пар без эталонной модели. Δ равна разности средних log p токенов выбранного и отклонённого ответов.'),
        experiment=('With β = 2 and γ = 1 the loss reaches ln 2 at Δ = 0.5. Try increasing γ.',
                    'При β = 2 и γ = 1 потеря достигает ln 2 при Δ = 0.5. Попробуйте увеличить γ.'),
        diagnostic=('Inspect γ/β and generated lengths. Correct ordering alone may fall short of the margin.',
                    'Проверьте зазор γ/β и длину генераций. Верный порядок пары ещё не означает достаточный зазор.'),
    ),
)
