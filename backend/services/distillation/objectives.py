"""Per-completion objectives. Tensor rows predict the next response token."""
from backend.services.lesson import Guide

METHODS = {
    'logit_kd': ('Logit KD', '1503.02531', Guide(
        'L = T² KL(softmax(z_teacher / T) ‖ softmax(z_student / T))',
        ('Match the teacher on reference continuations. Only response positions contribute.',
         'Ученик повторяет распределение учителя на эталонном продолжении. Промпт исключён из потерь.'),
        ('Try temperatures 1 and 2 on the same examples.', 'Сравните температуры 1 и 2 на одинаковых примерах.'),
        ('Check agreement at temperature 1.', 'Проверяйте совпадение предсказаний при температуре 1.'))),
    'on_policy': ('On-policy KD', '2306.13649', Guide(
        'y ~ q_student,  L = mean KL(p_teacher ‖ q_student) on prefixes of y',
        ('Sample from the student and learn from teacher predictions along that answer.',
         'Ученик сам пишет ответ, учитель оценивает каждый следующий токен на этом пути.'),
        ('Double the rollout length.', 'Удвойте длину генерации.'),
        ('Longer samples change the prefixes being scored.', 'При смене длины меняется набор оцениваемых контекстов.'))),
    'minillm': ('MiniLLM', '2306.08543', Guide(
        'L = mean wₜ [KL(q ‖ p) − log q(yₜ) · mean(i > t) log(p(yᵢ)/q(yᵢ))]',
        ('Sample from a teacher/student mixture. Combine reverse KL and future rewards.',
         'Генерация смешивает предсказания учителя и ученика. Обратная KL учитывает текущий шаг, награда учитывает продолжение.'),
        ('Compare teacher fractions 0 and 0.2.', 'Сравните доли учителя 0 и 0,2.'),
        ('The surrogate loss may be negative. Inspect KL separately.',
         'Значение функции потерь может быть отрицательным. Следите за KL отдельно.'))),
}


def catalog():
    return [dict(id=k, label=name, paper=paper, ru=g.localized('ru'), en=g.localized('en'))
            for k, (name, paper, g) in METHODS.items()]


def objective(method, student, teacher, tokens, temperature=1., mix=0.):
    """Return differentiable loss and detached token diagnostics for one unpadded sequence."""
    import torch

    if method not in METHODS:
        raise ValueError('Unknown distillation method')
    t = temperature if method == 'logit_kd' else 1.
    q = (student.float() / t).log_softmax(-1)
    p = (teacher.detach().float() / t).log_softmax(-1)
    agreement = (q.argmax(-1) == p.argmax(-1)).float().mean()
    if method != 'minillm':
        kl = (p.exp() * (p - q)).sum(-1).mean()
        return kl * t**2, kl.detach(), agreement

    # MiniLLM Eq. 7, one update per rollout, token-wise importance approximation.
    reverse = (q.exp() * (q - p)).sum(-1)
    sampled = q.gather(1, tokens[:, None]).flatten()
    with torch.no_grad():
        reward = p.gather(1, tokens[:, None]).flatten() - sampled
        future = reward.flip(0).cumsum(0).flip(0) - reward
        count = torch.arange(len(tokens)-1, -1, -1, device=q.device).clamp_min(1)
        weight = (1 - mix + mix * reward.double().exp()).reciprocal().float() if mix else 1.
    return (weight * (reverse - sampled * (future / count))).mean(), reverse.detach().mean(), agreement
