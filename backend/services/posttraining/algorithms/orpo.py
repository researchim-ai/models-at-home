from ..contract import Guide, Objective
from ..preferences import PreferenceLoss


class ORPOLoss(PreferenceLoss):
    beta_label = "λ"
    mean = True

    def pair(self, chosen, rejected):
        import torch.nn.functional as F

        def log_odds(log_p):
            # log(1 - exp(log_p)) loses precision near zero.
            log_p = log_p.clamp_max(-1e-7)
            return log_p - (-log_p.expm1()).log()

        gap = log_odds(chosen) - log_odds(rejected)
        return -chosen + self.beta * F.softplus(-gap), gap


POLICY = Objective(
    'orpo',
    'ORPO',
    'Combine supervised learning on chosen answers with an odds-ratio penalty.',
    'Объединяет обучение на выбранном ответе и штраф за предпочтение отклонённого. Без эталонной модели.',
    loss_factory=ORPOLoss,
    paper='2403.07691',
    example_ru='Из среднего log p получаем p и логарифм шансов log(p/(1−p)). Разность логарифмов шансов Δ определяет штраф. Потери равны −mean(log p выбранного) + λ·softplus(−Δ).',
    guide=Guide(
        formula='L = −mean(log p₊) + λ · softplus(−Δ)',
        use=('When chosen responses are strong demonstrations. Δ compares the log odds of the two answers.',
             'Когда выбранные ответы сами служат хорошими демонстрациями. Δ сравнивает логарифмы шансов двух ответов.'),
        experiment=('At λ = 0 the formula keeps only supervised learning on chosen answers. Compare both terms for positive λ.',
                    'При λ = 0 в формуле остаётся только обучение на выбранном ответе. Сравните вклад слагаемых при положительном λ.'),
        diagnostic=('High pair accuracy can hide weak demonstrations. Read a few chosen answers.',
                    'Высокая точность на парах может скрывать плохие демонстрации. Прочитайте несколько выбранных ответов.'),
    ),
)
