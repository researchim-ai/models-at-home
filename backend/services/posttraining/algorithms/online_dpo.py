from ..contract import Guide, Objective
from .dpo import DPOLoss


class OnlineDPOLoss(DPOLoss):
    mode = 'online'


POLICY = Objective(
    'online_dpo',
    'Online DPO',
    'Generate responses, then train on the highest and lowest Reward Lab scores.',
    'Генерирует ответы и выбирает пару по максимальной и минимальной награде. При равенстве всех наград группа пропускается.',
    loss_factory=OnlineDPOLoss,
    paper='2405.07863',
    example_ru='Версия Studio выбирает лучшую и худшую траектории из текущей группы. Награда задаёт только порядок. Затем сравниваем суммы log p с замороженной политикой и минимизируем softplus(−βΔ), как в DPO.',
    guide=Guide(
        formula='L = softplus(−βΔ)',
        use=('Use a reward function to build pairs from the current model. Δ measures the summed log probability gap relative to the frozen policy.',
             'Когда есть функция награды и нужны пары от текущей модели. Δ измеряет разрыв сумм log p относительно замороженной политики.'),
        experiment=('For [0.2, 0.9, 0.3] choose the second and reject the first. Change 0.9 to 9 and compare the pair.',
                    'Для [0.2, 0.9, 0.3] выбран второй ответ, отклонён первый. Замените 0.9 на 9 и сравните пару.'),
        diagnostic=('All-tied groups are skipped. Inspect generation diversity and scores before a long run.',
                    'При равенстве всех наград пара пропускается. Проверьте разнообразие генерации и оценки до длинного запуска.'),
    ),
)
