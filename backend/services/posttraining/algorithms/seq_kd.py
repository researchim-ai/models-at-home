from ..contract import Guide, Objective
from ..preferences import PreferenceLoss


class SequenceKDLoss(PreferenceLoss):
    mode = 'teacher'
    mean = True


POLICY = Objective(
    'seq_kd',
    'Sequence KD',
    'Train on saved teacher responses. No teacher weights or logits required.',
    'Дистилляция по сохранённым ответам учителя. Веса и логиты учителя не требуются.',
    loss_factory=SequenceKDLoss,
    paper='1606.07947',
    example_ru='Учитель заранее генерирует teacher_response. Студент минимизирует среднее −log p по токенам этого ответа, включая EOS. Это обучение на готовых последовательностях без доступа к распределению учителя.',
    guide=Guide(
        formula='L = −meanₜ log p(yₜ ∣ x, y₍<ₜ₎)',
        use=('Transfer behavior from saved teacher outputs. One response per prompt suffices.', 'Для переноса поведения учителя из заранее сохранённых ответов. Достаточно одного ответа на запрос.'),
        experiment=('Average loss over response tokens including EOS. Compare with mistakenly including the prompt.', 'Посчитайте среднюю потерю только по ответу, включая EOS. Сравните с ошибочным расчётом, включающим текст запроса.'),
        diagnostic=('Check truncated endings and teacher errors. Students learn those alongside good examples.', 'Проверьте обрезку концов и ошибки учителя. Студент учится воспроизводить их вместе с полезными примерами.'),
    ),
)
