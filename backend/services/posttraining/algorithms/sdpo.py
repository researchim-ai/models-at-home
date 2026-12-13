from ..contract import Objective

POLICY = Objective(
    'sdpo', 'SDPO', 'Self-distillation using a successful response as extra context.',
    'Использует успешный ответ как дополнительный контекст для самодистилляции.', 'sdpo', text_kl=0.01,
)
