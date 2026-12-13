from ..contract import Objective

POLICY = Objective(
    'dapo', 'DAPO', 'Dynamic sampling, asymmetric clipping and token reduction.',
    'Пересобирает группы, использует асимметричное ограничение и усреднение по токенам.', 'dapo', clip_high=0.28,
)
