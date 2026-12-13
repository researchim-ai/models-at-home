from ..contract import Objective

POLICY = Objective(
    'dr_grpo', 'Dr.GRPO', 'Center rewards without scaling by group deviation.',
    'Вычитает среднюю награду без деления на стандартное отклонение.', 'drgrpo', text_kl=0.001,
)
