from ..contract import Guide, Objective
from ..preferences import PreferenceLoss


class DPOLoss(PreferenceLoss):
    reference = True

    def pair(self, chosen, rejected):
        import torch.nn.functional as F

        gap = chosen - rejected
        return F.softplus(-self.beta * gap), gap


POLICY = Objective(
    'dpo',
    'DPO',
    'Learn from chosen/rejected responses using a frozen reference.',
    'Учит предпочитать chosen вместо rejected относительно исходной модели.',
    loss_factory=DPOLoss,
    paper='2305.18290',
    example_ru='Для каждого ответа вычитаем из суммы логарифмов вероятностей студента сумму для замороженной модели. Разность этих оценок Δ должна расти. Потери softplus(−βΔ) при Δ=0 равны ln 2.',
    guide=Guide(
        formula='L = softplus(−βΔ)',
        use=('For labelled pairs. Δ is the chosen minus rejected log probability sum gap relative to the frozen model.',
             'Для размеченных пар. Δ сравнивает разрыв суммарных log p у выбранного и отклонённого ответов с тем же разрывом у замороженной модели.'),
        experiment=('Identical policies give Δ = 0 and loss ln 2. Swap answers after an update and check the sign of Δ.',
                    'При одинаковых политиках Δ = 0 и потеря равна ln 2. Поменяйте ответы местами после обновления и проверьте знак Δ.'),
        diagnostic=('Check chosen win rate on held-out pairs. Compare lengths across both columns.',
                    'Проверьте, выигрывает ли выбранный ответ на новых парах. Сравните длины ответов в обеих колонках.'),
    ),
)
