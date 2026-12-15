from backend.services.lesson import Guide


GUIDES = {
    'continuous': ('Smooth L1', Guide(
        formula='L = mean_valid SmoothL1(â, a)',
        use=('For continuous coordinates and velocities. Small errors incur a quadratic cost, large ones a linear cost.',
             'Для непрерывных координат и скоростей. Малые ошибки штрафуются квадратично, большие линейно.'),
        experiment=('Compare each axis at the first and last steps of an action chunk.',
                    'Сравните прогноз каждой оси на первом и последнем шаге последовательности.'),
        diagnostic=('Check axis order, units and the padding mask.',
                    'Проверьте порядок осей, единицы измерения и маску заполнения.'),
    )),
    'discrete': ('Cross entropy', Guide(
        formula='L = −mean_valid log p(class)',
        use=('Predict a command from a fixed set at each step.',
             'Для выбора одной команды из фиксированного списка на каждом шаге.'),
        experiment=('Compare accuracy with always choosing the most frequent command.',
                    'Сравните точность с постоянным выбором самой частой команды.'),
        diagnostic=('Check rare classes and the mapping from indices to names.',
                    'Проверьте ошибки редких классов и соответствие индексов названиям.'),
    )),
    'hybrid': ('Hybrid actions', Guide(
        formula='L = SmoothL1 + mean(CE heads)',
        use=('Combine continuous movement with discrete commands.',
             'Совместите движение по непрерывным осям и дискретные команды.'),
        experiment=('Compare movement error and per-command accuracy separately.',
                    'Сравните ошибку движения и точность каждой команды отдельно.'),
        diagnostic=('Verify that continuous coordinates precede class indices.',
                    'Проверьте, что непрерывные координаты идут перед индексами классов.'),
    )),
    'act': ('ACT', Guide(
        formula='L = L1 + λ KL',
        use=('Predict action chunks from an image and state. Text instructions are unused.',
             'Предсказывает блок действий по изображению и состоянию. Текстовая инструкция не используется.'),
        experiment=('Compare early and late actions across chunk lengths.',
                    'Сравните первые и последние действия в блоках разной длины.'),
        diagnostic=('Check missing steps at demonstration boundaries and axis order.',
                    'Проверьте пропуски на концах демонстраций и порядок координат.'),
    )),
    'openvla': ('OpenVLA', Guide(
        formula='image + instruction → action tokens',
        use=('Learn tokens for one seven-dimensional action without a separate state vector.',
             'Обучение по токенам одного семимерного действия без отдельного вектора состояния.'),
        experiment=('Compare a decoded action with the original demonstration.',
                    'Сверьте декодированное действие с исходной демонстрацией.'),
        diagnostic=('Check gripper range 0 to 1, horizon 1 and state_dim = 0.',
                    'Проверьте диапазон захвата от 0 до 1, горизонт 1 и state_dim = 0.'),
    )),
    'smolvla': ('SmolVLA · Flow matching', Guide(
        formula='image + instruction + state → action chunk',
        use=('Adapt action sequence prediction using demonstrations.',
             'Адаптирует предсказание последовательности действий по демонстрациям.'),
        experiment=('Compare expert-only training and unfreezing the backbone on identical data.',
                    'Сравните обучение только эксперта действий с разморозкой основы при одинаковых данных.'),
        diagnostic=('Check camera key, state normalization and chunk length.',
                    'Проверьте имя камеры, нормализацию состояния и длину блока.'),
    )),
    'pi0': ('π0 · Flow matching', Guide(
        formula='image + instruction + state → action chunk',
        use=('Generate an action chunk from noise conditioned on observations and instructions.',
             'Модель восстанавливает блок действий из шума с учётом наблюдения и инструкции.'),
        experiment=('Compare several predictions from one initial state.',
                    'Сравните несколько прогнозов с одного начального состояния.'),
        diagnostic=('Check for complete chunks and access to the PaliGemma tokenizer.',
                    'Проверьте, что демонстрации содержат полные блоки и доступен токенизатор PaliGemma.'),
    )),
}

OFFLINE = {
    'iql': ('2110.06169', ['continuous', 'discrete']),
    'awac': ('2006.09359', ['discrete']),
    'cql': ('2006.04779', ['discrete']),
}
GUIDES.update({
    'iql': ('IQL', Guide(
        formula='δ = Q_target(s,a) − V(s), Lᵥ = E[|τ − 1(δ < 0)| δ²], w = exp(δ/T)',
        use=('Fit a value expectile and emphasize better recorded actions. Continuous actions use a unit Gaussian in normalized coordinates.',
             'V приближает экспектиль оценок Q. Действия с положительным преимуществом получают больший вес. Для непрерывных действий используется гауссовская политика с единичной дисперсией в нормализованных координатах.'),
        experiment=('Compare expectiles 0.5 and 0.7 on the same transitions.', 'Сравните экспектили 0,5 и 0,7 на одинаковых переходах.'),
        diagnostic=('Watch the advantage and test return in a simulator.', 'Следите за преимуществом и измеряйте суммарную награду в симуляторе.'),
    )),
    'awac': ('AWAC', Guide(
        formula='A = Q(s,a) − Σ π(b|s)Q(s,b), Lπ = −E[exp(A/T) log π(a|s)]',
        use=('Weight logged actions using the exact categorical baseline. Offline phase only.',
             'Взвешивает действия из записей по их преимуществу над средним действием текущей политики. Реализована офлайн-фаза.'),
        experiment=('Compare temperatures 1 and 3.', 'Сравните температуры 1 и 3.'),
        diagnostic=('Check whether a few transitions dominate the loss.', 'Проверьте, не определяют ли несколько переходов почти всю функцию потерь.'),
    )),
    'cql': ('CQL', Guide(
        formula='LQ = TD² + α (log Σ exp Q(s,b) − Q(s,a))',
        use=('Penalize inflated values of unseen discrete actions. The deployment head learns the greedy choice of the twin critics.',
             'Штрафует завышенные оценки редких команд. В экспортируемую голову переносится жадный выбор двух критиков.'),
        experiment=('Compare α = 0.1 and 1 on held-out episodes.', 'Сравните α = 0,1 и 1 на отдельных эпизодах.'),
        diagnostic=('Measure return separately from agreement with demonstrations.', 'Оценивайте суммарную награду отдельно от совпадений с демонстрациями.'),
    )),
})
