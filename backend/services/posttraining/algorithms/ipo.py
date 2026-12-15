from ..contract import Guide, Objective
from ..preferences import PreferenceLoss


class IPOLoss(PreferenceLoss):
    reference = True
    mean = True

    def pair(self, chosen, rejected):
        gap = chosen - rejected
        return (gap - 0.5 / self.beta).square(), gap


POLICY = Objective(
    'ipo',
    'IPO',
    'Target a finite preference gap using length-normalized log probabilities.',
    'Приближает разрыв между ответами к заданной величине. Нужна эталонная модель.',
    loss_factory=IPOLoss,
    paper='2310.12036',
    example_ru='Версия с нормировкой по длине. Для каждого ответа усредняем по токенам разность log p студента и эталона. Потери (Δ − 1/(2β))² минимальны при конечном разрыве Δ. При β=0.1 цель равна 5.',
    guide=Guide(
        formula='L = (Δ − 1/(2β))²',
        use=('Use for a finite preference gap. Δ compares mean token log probabilities adjusted by the reference.',
             'Когда нужен конечный разрыв предпочтений. Δ сравнивает средние log p двух ответов с поправкой на эталонную модель.'),
        experiment=('At β = 0.1 the target is 5. Double β and check that the minimum moves to 2.5.',
                    'При β = 0.1 цель равна 5. Удвойте β и проверьте, что минимум сместился к 2.5.'),
        diagnostic=('Check distance to target. Overshooting also increases loss.',
                    'Смотрите расстояние до цели. Разрыв выше цели тоже увеличивает потерю.'),
    ),
)
