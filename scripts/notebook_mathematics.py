"""Bilingual derivations and hand-checkable numerical examples for paper studies."""
from textwrap import dedent


def entry(equations, ru, en, symbols_ru, symbols_en, numeric):
    return dict(equations=dedent(equations).strip(), explanation=[ru, en],
                symbols=[symbols_ru, symbols_en], numeric=dedent(numeric).strip())


PAPER_MATH = {
'01-attention': entry(r'''
$$
S_{ij}=\frac{\sum_{d=1}^{D}Q_{id}K_{jd}}{\sqrt D},\qquad
P_{ij}=\frac{e^{S_{ij}+M_{ij}}}{\sum_{k=1}^{T}e^{S_{ik}+M_{ik}}}
$$
$$
O_{id}=\sum_{j=1}^{T}P_{ij}V_{jd},\qquad
\frac{\partial P_j}{\partial S_k}=P_j(\mathbf{1}_{j=k}-P_k).
$$
''',
'1. Dot product сравнивает query позиции i с каждым key позиции j. При независимых компонентах с variance 1 сумма D произведений имеет variance D; деление на квадратный корень из D возвращает масштаб порядка 1. Это допущение для объяснения scaling, а не точная статистическая модель всех trained representations.\n\n2. Маска прибавляется **до softmax**. При запрещённой позиции M=-∞ экспонента равна нулю. Softmax нормирует строку по всем keys; он не нормирует по features.\n\n3. Полученные вероятности задают convex combination строк V. Поэтому для одного scalar output результат лежит между минимальным и максимальным V. Attention weights не являются автоматически объяснением причин решения модели.\n\n4. Производная softmax связывает scores: увеличение одного score уменьшает относительный вес других. В коде эту производную вычисляет autograd.\n\n**Вручную:** scores 0 и ln(3) дают веса 1/4 и 3/4. При V=2 и 10 ответ равен 8. Числовая ячейка ниже проверяет результат и форму.',
'1. A dot product compares query i with every key j. Under independent unit-variance components, D products have total variance D; dividing by sqrt(D) restores an order-one scale. This motivates scaling rather than exactly modeling all trained representations.\n\n2. Add the mask **before softmax**. A forbidden position has M=-∞ and zero exponential weight. Normalize over keys, not features.\n\n3. Probabilities form a convex combination of V rows. A scalar output therefore lies between the smallest and largest V. Attention weights are not automatically causal explanations.\n\n4. The softmax derivative couples scores: increasing one reduces the others’ relative weights. Autograd computes this derivative in code.\n\n**By hand:** scores 0 and ln(3) give weights 1/4 and 3/4. For values 2 and 10 the output is 8. The numerical cell verifies the value and shape.',
[('B, H, T, D','batch, головы, позиции и ширина головы','Q, K, V: [B,H,T,D]'),('S, M, P','scores, additive mask, probabilities','[B,H,T,T]'),('O','взвешенные values','[B,H,T,D]')],
[('B, H, T, D','batch, heads, positions, head width','Q, K, V: [B,H,T,D]'),('S, M, P','scores, additive mask, probabilities','[B,H,T,T]'),('O','weighted values','[B,H,T,D]')],
'''
# Hand calculation: exp(0):exp(log(3)) = 1:3.
manual_scores = torch.tensor([0., math.log(3)], dtype=torch.float64)
manual_weights = manual_scores.softmax(-1)
manual_values = torch.tensor([2., 10.], dtype=torch.float64)
manual_result = manual_weights @ manual_values
print('weights:', manual_weights.tolist(), 'weighted value:', manual_result.item())
assert torch.allclose(manual_weights, torch.tensor([0.25, 0.75], dtype=torch.float64))
assert abs(manual_result.item() - 8.) < 1e-12
'''),
'02-rope': entry(r'''
$$
R(\phi)=\begin{pmatrix}\cos\phi&-\sin\phi\\\sin\phi&\cos\phi\end{pmatrix},\qquad
\theta_i=b^{-2i/D}.
$$
$$
R(m\theta)^\top R(n\theta)=R((n-m)\theta),\qquad
\langle R_mq,R_nk\rangle=\langle q,R_{n-m}k\rangle.
$$
''',
'1. Каждые две координаты образуют плоскость. Матрица R поворачивает вектор в ней, не изменяя длину: RᵀR=I. Это можно проверить раскрытием произведения и тождеством sin²+cos²=1.\n\n2. Повороты складываются: R(a)R(b)=R(a+b), а transpose меняет знак угла. Отсюда R(mθ)ᵀR(nθ)=R((n-m)θ). Подставляя это в dot product, получаем зависимость от разности позиций.\n\n3. Несколько частот дают несколько пар вращений. В коде частоты имеют форму [D/2], positions — [T], а их произведение broadcast даёт [T,D/2]. Stacking двух компонент возвращает [T,D].\n\n**Вручную:** поворот (1,0) на π/2 даёт (0,1). Если одинаково повернуть два вектора, их dot product сохранится. Relative identity относится к фиксированным исходным q/k; реальные embeddings также меняются от содержания токенов.',
'1. Each coordinate pair defines a plane. R rotates within it while preserving length: RᵀR=I, obtained by expanding the product and using sin²+cos²=1.\n\n2. Rotations compose as R(a)R(b)=R(a+b); transposition reverses the angle. Thus R(mθ)ᵀR(nθ)=R((n-m)θ), yielding the relative-position dot product.\n\n3. Multiple frequencies rotate different pairs. Frequencies [D/2] broadcast with positions [T] to produce angles [T,D/2]; stacking the two coordinates returns [T,D].\n\n**By hand:** rotating (1,0) by π/2 gives (0,1). Rotating both vectors identically preserves their dot product. The relative identity concerns fixed initial q/k; actual embeddings also depend on token content.',
[('m, n','позиции query и key','скаляры или [T]'),('b, θᵢ','base частот и частота пары','b>0, i=0…D/2−1'),('R, q, k','поворот пары и исходные векторы','R: [2,2], q/k: [D]')],
[('m, n','query and key positions','scalars or [T]'),('b, θᵢ','frequency base and pair frequency','b>0, i=0…D/2−1'),('R, q, k','pair rotation and original vectors','R: [2,2], q/k: [D]')],
'''
angle = math.pi / 2
rotation = torch.tensor([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]], dtype=torch.float64)
unit = torch.tensor([1., 0.], dtype=torch.float64)
print('quarter-turn:', (rotation @ unit).tolist())
assert torch.allclose(rotation @ unit, torch.tensor([0., 1.], dtype=torch.float64), atol=1e-12)
assert torch.allclose(rotation.T @ rotation, torch.eye(2, dtype=torch.float64), atol=1e-12)
'''),
'03-lora': entry(r'''
$$
\Delta W=sBA,\quad s=\frac{\alpha}{r},\quad Y=XW_0^\top+sXA^\top B^\top.
$$
$$
\frac{\partial L}{\partial B}=sG^\top XA^\top,\qquad
\frac{\partial L}{\partial A}=sB^\top G^\top X,\quad G=\frac{\partial L}{\partial Y}.
$$
''',
'1. Для Linear PyTorch хранит W в порядке [out,in], поэтому forward использует x@Wᵀ. Сначала A переводит in→r, затем B — r→out. Порядок B@A важен: A@B обычно имеет другую форму и другой смысл.\n\n2. Число trainable parameters — r·in+out·r, вместо out·in. Это экономия только для trainable matrices; base weights и activation memory из модели не исчезают.\n\n3. По chain rule градиент A содержит B. Если B=0, первый gradient A нулевой. Градиент B зависит от случайной A и обычно ненулевой. Нулевые A и B дают неподвижную точку для адаптера.\n\n4. Merge алгебраически подставляет W0+sBA в обычный Linear. Изменение порядка float32-операций объясняет небольшое численное расхождение.\n\n**Вручную:** A=[1,2], B=[3,4]ᵀ, s=2. Для x=[1,−1] адаптер добавляет [−6,−8].',
'1. PyTorch stores Linear weights as [out,in], so forward uses x@Wᵀ. A maps in→r and B maps r→out. B@A matters: A@B normally has a different shape and meaning.\n\n2. There are r·in+out·r trainable parameters instead of out·in. This saves trainable matrices, not base weights or activations.\n\n3. By the chain rule, A’s gradient contains B. At B=0 the initial A gradient vanishes, while B’s gradient usually remains nonzero because A is random. Zeroing both creates a stationary adapter.\n\n4. Merging substitutes W0+sBA into a normal Linear. Float32 operation order explains small numerical differences.\n\n**By hand:** A=[1,2], B=[3,4]ᵀ, s=2. For x=[1,−1], the adapter adds [−6,−8].',
[('X, W₀','batch входов размера N и frozen base','[N,in], [out,in]'),('A, B','down/up матрицы LoRA','[r,in], [out,r]'),('G, s','градиент по output и scale','[N,out], α/r')],
[('X, W₀','input batch of size N and frozen base','[N,in], [out,in]'),('A, B','LoRA down/up matrices','[r,in], [out,r]'),('G, s','output gradient and scale','[N,out], α/r')],
'''
manual_A = torch.tensor([[1., 2.]])
manual_B = torch.tensor([[3.], [4.]])
manual_x = torch.tensor([[1., -1.]])
manual_delta = 2 * manual_x @ manual_A.T @ manual_B.T
print('adapter delta:', manual_delta.tolist())
assert torch.equal(manual_delta, torch.tensor([[-6., -8.]]))
assert torch.equal(2 * manual_x @ (manual_B @ manual_A).T, manual_delta)
'''),
'04-universal': entry(r'''
$$
h_{s+1}=f_\theta(h_s+e_s),\quad J_j=\frac{\partial h_{j+1}}{\partial h_j}.
$$
$$
\frac{\partial L}{\partial\theta}=\sum_{s=0}^{S-1}
\frac{\partial L}{\partial h_S}\left(J_{S-1}\cdots J_{s+1}\right)
\frac{\partial f_\theta(h_s+e_s)}{\partial\theta}.
$$
''',
'1. Разворачиваем рекуррентное ядро по глубине: fθ применяется несколько раз, но θ — один и тот же tensor параметров. Поэтому количество уникальных параметров не умножается на число проходов.\n\n2. Каждый проход даёт собственный путь зависимости loss от θ. Chain rule суммирует эти пути; произведение Jacobians передаёт влияние раннего прохода через более поздние. Пустое произведение для последнего прохода — identity.\n\n3. Detach h перед очередным проходом заменяет derivative предыдущей истории нулём. Forward остаётся тем же, но часть суммы для backward исчезает. Это осознанная смена градиента, а не эквивалентный checkpointing.\n\n**Скалярный пример:** h0=1, fθ(h)=θh, θ=2, три прохода. h3=8 и d h3/dθ=3θ²=12. Если перед каждым следующим проходом делать detach, останется только последний локальный путь: gradient=4.',
'1. Unroll the core over depth: fθ runs repeatedly, but θ remains the same parameter tensor. Unique parameter count therefore does not multiply by the iteration count.\n\n2. Every application creates a loss-to-θ path. The chain rule sums these paths; products of Jacobians carry early effects through later applications. The final step has an empty product, equal to identity.\n\n3. Detaching h zeros the derivative through prior history. The forward computation stays identical, but part of the backward sum disappears. This changes the gradient rather than performing equivalent checkpointing.\n\n**Scalar example:** h0=1, fθ(h)=θh, θ=2, three iterations give h3=8 and d h3/dθ=3θ²=12. Detaching before later iterations leaves only the final local path, giving gradient=4.',
[('hₛ, eₛ','hidden state и depth signal','[B,T,D] и broadcast [D]'),('θ, S','общие параметры и глубина','один набор θ, S проходов'),('∂h/∂h','Jacobian одного прохода','цепочка в backward')],
[('hₛ, eₛ','hidden state and depth signal','[B,T,D] and broadcast [D]'),('θ, S','shared parameters and depth','one θ set, S iterations'),('∂h/∂h','one-step Jacobian','backward chain')],
'''
scalar_theta = torch.tensor(2., requires_grad=True)
h = torch.tensor(1.)
for _ in range(3): h = scalar_theta * h
h.backward(); full = scalar_theta.grad.item()
scalar_theta.grad = None; h = torch.tensor(1.)
for index in range(3): h = scalar_theta * (h.detach() if index else h)
h.backward(); truncated = scalar_theta.grad.item()
print('full gradient:', full, 'truncated gradient:', truncated)
assert full == 12 and truncated == 4
'''),
'05-clip': entry(r'''
$$
u_i=\frac{f(x_i)}{\|f(x_i)\|_2},\quad v_j=\frac{g(t_j)}{\|g(t_j)\|_2},\quad
s_{ij}=\frac{u_i^\top v_j}{\tau}.
$$
$$
L_{I\to T}=-\frac1B\sum_i\log\frac{e^{s_{ii}}}{\sum_j e^{s_{ij}}},\quad
L=\frac{L_{I\to T}+L_{T\to I}}2.
$$
''',
'1. Нормированные embeddings имеют длину 1: dot product превращается в cosine similarity. Отдельная температура τ определяет, насколько резко различаются близкие scores. В коде exp(log_scale)=1/τ; log-scale позволяет обучать положительный множитель.\n\n2. Для изображения i правильная подпись имеет индекс i. Cross entropy — negative log probability диагонали после row-wise softmax. Transpose даёт обратную задачу text→image.\n\n3. Производная row loss по score: p_j−1[j=i]. Правильная пара получает отрицательный gradient score и при gradient descent усиливается. Остальные пары в batch конкурируют с ней.\n\n**Вручную:** при двух одинаковых scores p=1/2, loss=ln(2). Для единичных ортогональных embeddings и scale=ln(3) diagonal probability=3/4, loss=−ln(3/4). Это проверяет normalizer и диагональные labels.',
'1. Unit-length embeddings turn dot products into cosine similarities. Temperature τ controls score sharpness. The code uses exp(log_scale)=1/τ, keeping the learned scale positive.\n\n2. Image i matches caption i. Cross entropy is the negative log diagonal probability after row-wise softmax. Transposition yields text→image retrieval.\n\n3. The row-loss score derivative is p_j−1[j=i]. Gradient descent increases the positive score relative to its batch competitors.\n\n**By hand:** two equal scores give p=1/2 and loss=ln(2). Orthogonal unit embeddings with scale=ln(3) give diagonal probability 3/4 and loss=−ln(3/4), checking both normalization and diagonal labels.',
[('f, g','image/text encoders','[B,input] → [B,D]'),('u, v, S','unit embeddings и similarities','[B,D], [B,D], [B,B]'),('τ','температура','положительный скаляр')],
[('f, g','image/text encoders','[B,input] → [B,D]'),('u, v, S','unit embeddings and similarities','[B,D], [B,D], [B,B]'),('τ','temperature','positive scalar')],
'''
manual_similarities = torch.eye(2) * math.log(3)
manual_clip_loss = F.cross_entropy(manual_similarities, torch.arange(2))
print('CLIP loss:', manual_clip_loss.item(), 'expected:', -math.log(0.75))
assert abs(manual_clip_loss.item() + math.log(0.75)) < 1e-6
assert abs(F.cross_entropy(torch.zeros(2,2),torch.arange(2)).item() - math.log(2)) < 1e-6
'''),
'06-dpo': entry(r'''
$$
z=\beta\left[\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\rm ref}(y_w\mid x)}-
\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\rm ref}(y_l\mid x)}\right],\quad L=-\log\sigma(z).
$$
$$
\log\pi(y\mid x)=\sum_t m_t\log\pi(y_t\mid x,y_{<t}),\qquad
\frac{\partial L}{\partial z}=\sigma(z)-1.
$$
''',
'1. Начинаем с разницы implicit rewards: каждый ответ оценивается через log policy/reference ratio. Константа, зависящая только от prompt x, сокращается при вычитании chosen и rejected. Это связывает preference comparison с относительными вероятностями.\n\n2. Logistic loss по z велик, когда relative margin отрицательный. Производная σ(z)−1 всегда неположительна: minimization толкает z вверх, но сила сигнала уменьшается для уверенно правильной пары.\n\n3. Для последовательности используем chain rule вероятности: произведение token probabilities становится суммой логарифмов. Mask m исключает prompt и padding; shifted logits должны соответствовать следующему target token.\n\n**Вручную:** при policy=reference z=0, L=ln(2), dL/dz=−1/2. По независимым chosen/rejected log probabilities gradients равны −β/2 и +β/2. Это локальный расчёт; в настоящей policy logits связаны нормировкой.',
'1. Start from the difference in implicit rewards, each based on the policy/reference log ratio. The prompt-only constant cancels between chosen and rejected, linking preference comparison to relative probabilities.\n\n2. Negative relative margins have high logistic loss. Its derivative σ(z)−1 is nonpositive, pushing z upward while weakening for confidently correct pairs.\n\n3. The probability chain rule turns token-probability products into log-probability sums. Mask m excludes prompt and padding; shifted logits must match the next target token.\n\n**By hand:** policy=reference gives z=0, L=ln(2), dL/dz=−1/2. Independent chosen/rejected log-probability gradients are −β/2 and +β/2. This is a local calculation; a real policy’s logits are coupled by normalization.',
[('x, y_w, y_l','prompt, chosen и rejected','последовательности'),('mₜ','маска токенов ответа','[B,T], значения 0/1'),('β, z','scale и relative margin','скаляр и [B]')],
[('x, y_w, y_l','prompt, chosen, rejected','sequences'),('mₜ','response-token mask','[B,T], values 0/1'),('β, z','scale and relative margin','scalar and [B]')],
'''
manual_margin = torch.tensor(0., requires_grad=True)
manual_dpo = -F.logsigmoid(manual_margin)
manual_dpo.backward()
print('initial loss:', manual_dpo.item(), 'margin gradient:', manual_margin.grad.item())
assert abs(manual_dpo.item() - math.log(2)) < 1e-6
assert manual_margin.grad.item() == -0.5
'''),
'07-grpo': entry(r'''
$$
A_i=\frac{r_i-\bar r}{\max(\sigma_r,\epsilon)},\quad
\rho_{it}=\exp(\ell_{it}-\ell^{\rm old}_{it}).
$$
$$
J_i=\frac{\sum_t m_{it}\left[\min(\rho_{it}A_i,\operatorname{clip}(\rho_{it},1-c,1+c)A_i)-\beta k_{it}\right]}{\max(1,\sum_t m_{it})},
\quad L=-\frac1G\sum_i J_i.
$$
$$
k=e^d-d-1,\qquad d=\ell^{\rm ref}-\ell,\qquad k=\frac{d^2}{2}+O(d^3).
$$
''',
'1. Центрируем rewards внутри одной группы ответов на один prompt. Деление на std задаёт масштаб; epsilon защищает от деления на ноль. Выбор population/sample std является convention, который влияет на масштаб advantages.\n\n2. Ratio сравнивает текущую policy с policy, собравшей rollout. Old log-probs сохраняются: их пересчёт по текущей policy дал бы ratio=1 и потерял бы значение off-policy comparison.\n\n3. Для A>0 clipping создаёт plateau при ratio>1+c; для A<0 plateau возникает при ratio<1−c. Min выбирает консервативную ветку surrogate.\n\n4. Exp(d)−d−1 неотрицательно по неравенству exp(d)≥1+d. Разложение около нуля показывает квадратичный штраф небольших log-prob deviations. Это token estimator, а не точное вычисление KL по всему словарю.\n\n**Вручную:** rewards [0,2] имеют population mean=1, std=1 и advantages [−1,+1]. При A=1, ratio=1.5, c=0.2 surrogate равен 1.2; при d=0 KL estimator равен 0.',
'1. Center rewards within a single prompt’s response group. Standard deviation sets the scale; epsilon prevents division by zero. Population versus sample std is a convention affecting advantage scale.\n\n2. Ratios compare the current policy with the rollout policy. Save old log-probabilities; recomputing them from the current policy forces ratio=1 and removes the off-policy comparison.\n\n3. For A>0, clipping plateaus above ratio=1+c; for A<0, below 1−c. The minimum selects the conservative surrogate branch.\n\n4. Exp(d)−d−1 is nonnegative because exp(d)≥1+d. Its expansion near zero gives a quadratic small-deviation penalty. This is a token estimator, not an exact vocabulary-wide KL.\n\n**By hand:** rewards [0,2] have population mean=1, std=1, advantages [−1,+1]. With A=1, ratio=1.5, c=0.2, the surrogate is 1.2. At d=0 the KL estimator is zero.',
[('G, T','ответов на prompt и токенов ответа','[G,T]'),('r, A, m','reward, advantage и token mask','[G], [G], [G,T]'),('ℓ, c, β','log-prob, clipping radius, KL weight','[G,T] и скаляры')],
[('G, T','responses per prompt and response tokens','[G,T]'),('r, A, m','reward, advantage, token mask','[G], [G], [G,T]'),('ℓ, c, β','log-probability, clip radius, KL weight','[G,T] and scalars')],
'''
manual_rewards = torch.tensor([0., 2.])
manual_advantages = (manual_rewards - manual_rewards.mean()) / manual_rewards.std(unbiased=False)
assert torch.equal(manual_advantages, torch.tensor([-1., 1.]))
manual_ratio = torch.tensor(1.5)
manual_surrogate = torch.minimum(manual_ratio, manual_ratio.clamp(0.8, 1.2))
assert abs(manual_surrogate.item() - 1.2) < 1e-6
print('advantages:', manual_advantages.tolist(), 'clipped positive surrogate:', manual_surrogate.item())
'''),
'08-ddpm': entry(r'''
$$
q(x_t\mid x_0)=\mathcal N(\sqrt{\bar\alpha_t}x_0,(1-\bar\alpha_t)I),\quad
\bar\alpha_t=\prod_{s=0}^t(1-\beta_s).
$$
$$
\hat x_0=\frac{x_t-\sqrt{1-\bar\alpha_t}\,\epsilon_\theta(x_t,t)}{\sqrt{\bar\alpha_t}},\quad
L_{\rm simple}=\mathbb E\|\epsilon-\epsilon_\theta(x_t,t)\|^2.
$$
$$
\tilde\beta_t=\beta_t\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t},\qquad \bar\alpha_{-1}=1.
$$
''',
'1. Несколько Gaussian noising steps можно объединить в одну условную Gaussian. Коэффициенты сигнала перемножаются, поэтому появляется alpha_bar. Дисперсии независимых noise terms складываются, давая 1−alpha_bar. Это позволяет обучать случайный t без вычисления всех предыдущих x.\n\n2. Решая forward equation относительно x0, получаем reconstruction formula. Если подставить настоящий noise, восстановление должно быть точным с учётом rounding. Predictor даёт только оценку noise, поэтому его reconstruction может ошибаться.\n\n3. Упрощённый epsilon MSE связан с обучением reverse conditionals; он не совпадает с любым произвольно взвешенным ELBO без дополнительных коэффициентов. Здесь используем именно L_simple и fixed posterior variance.\n\n4. Для t=0 previous alpha_bar=1, поэтому posterior variance=0. Это объясняет отсутствие дополнительного noise на финальном шаге.\n\n**Вручную:** alpha_bar=0.64, x0=2, epsilon=−1 дают x_t=0.8·2+0.6·(−1)=1. Обратная формула возвращает 2.',
'1. Repeated Gaussian noising can be combined into one conditional Gaussian. Signal coefficients multiply into alpha_bar, while independent noise variances sum to 1−alpha_bar. Training can therefore sample t without computing earlier states.\n\n2. Solving the forward equation for x0 yields the reconstruction formula. Known true noise should recover x0 up to rounding; a learned noise estimate may not.\n\n3. Simplified epsilon MSE relates to learning reverse conditionals, but is not identical to every weighted ELBO without extra coefficients. We explicitly use L_simple and fixed posterior variance.\n\n4. At t=0, previous alpha_bar=1 and posterior variance=0, explaining the absence of final added noise.\n\n**By hand:** alpha_bar=0.64, x0=2, epsilon=−1 give x_t=0.8·2+0.6·(−1)=1. Reconstruction returns 2.',
[('x₀, xₜ, ε','данные, noisy sample и standard noise','одинаковая форма [B,D]'),('βₜ, ᾱₜ','noise schedule и накопленный signal','[T], 0<β<1'),('εθ, β̃ₜ','noise predictor и posterior variance','[B,D], скаляр на шаг')],
[('x₀, xₜ, ε','data, noisy sample, standard noise','matching shape [B,D]'),('βₜ, ᾱₜ','noise schedule and accumulated signal','[T], 0<β<1'),('εθ, β̃ₜ','noise predictor and posterior variance','[B,D], scalar per step')],
'''
manual_abar, manual_clean, manual_noise = 0.64, 2., -1.
manual_noisy = math.sqrt(manual_abar) * manual_clean + math.sqrt(1-manual_abar) * manual_noise
manual_recovered = (manual_noisy - math.sqrt(1-manual_abar)*manual_noise) / math.sqrt(manual_abar)
print('noisy:', manual_noisy, 'recovered:', manual_recovered)
assert abs(manual_noisy-1.) < 1e-12 and abs(manual_recovered-2.) < 1e-12
'''),
'09-flow': entry(r'''
$$
x_t=(1-t)x_0+tx_1,\quad u_t=\frac{dx_t}{dt}=x_1-x_0,\quad
L=\mathbb E_{t,x_0,x_1}\|v_\theta(x_t,t)-u_t\|^2.
$$
$$
v^*(x,t)=\mathbb E[u_t\mid x_t=x],\qquad
x_{k+1}=x_k+\Delta t\,v_\theta(x_k,t_k).
$$
''',
'1. Дифференцируем линейную интерполяцию по t: derivative (1−t)x0 равна −x0, а tx1 — x1. Для одной выбранной пары endpoints скорость постоянна. Это target velocity, которую легко вычислить во время обучения.\n\n2. Но сеть не видит endpoints, только текущую точку и t. Для MSE оптимальный predictor — conditional expectation target. Это следует из разложения squared error на variance target и квадрат отклонения predictor от conditional mean. Поэтому loss не обязан исчезать при пересечении paths.\n\n3. При sampling решаем dx/dt=vθ(x,t). Euler использует локальную касательную и имеет first-order global error при обычных условиях гладкости. Меньший dt улучшает численное решение заданного поля, а не исправляет неверно обученную модель.\n\n**Вручную:** x0=−1, x1=3: x_t=−1+4t и velocity=4. Четыре Euler steps dt=1/4 с точной постоянной velocity дают конечную точку 3.',
'1. Differentiate the interpolation: the derivative of (1−t)x0 is −x0 and of tx1 is x1. Each endpoint pair has constant target velocity, readily available during training.\n\n2. The model sees only the current point and t, not endpoints. The MSE-optimal predictor is the conditional expectation, obtained by decomposing squared error into target variance and squared deviation from the conditional mean. Intersecting paths can therefore leave nonzero loss.\n\n3. Sampling solves dx/dt=vθ(x,t). Euler follows local tangents and has first-order global error under regular smoothness assumptions. Smaller dt improves integration of the given field, not an incorrectly learned field.\n\n**By hand:** x0=−1, x1=3 give x_t=−1+4t and velocity=4. Four Euler steps at dt=1/4 with exact constant velocity reach 3.',
[('x₀, x₁','base sample и target data','[B,D]'),('t, xₜ','время в [0,1] и точка пути','[B,1], [B,D]'),('u, vθ, Δt','target/predicted velocity и шаг ODE','[B,D], [B,D], скаляр')],
[('x₀, x₁','base sample and target data','[B,D]'),('t, xₜ','time in [0,1] and path point','[B,1], [B,D]'),('u, vθ, Δt','target/predicted velocity and ODE step','[B,D], [B,D], scalar')],
'''
manual_start, manual_end = -1., 3.
manual_velocity = manual_end - manual_start
manual_state = manual_start
for _ in range(4): manual_state += 0.25 * manual_velocity
print('linear path velocity:', manual_velocity, 'Euler endpoint:', manual_state)
assert manual_velocity == 4. and manual_state == 3.
'''),
'10-act': entry(r'''
$$
z=\mu+\exp(\tfrac12\log\sigma^2)\odot\epsilon,\quad \epsilon\sim\mathcal N(0,I).
$$
$$
L_{\rm rec}=\frac{\sum_{b,k,d}m_{bk}|\hat a_{bkd}-a_{bkd}|}{D_a\sum_{b,k}m_{bk}},\quad
D_{\rm KL}=\frac1{2B}\sum_{b,j}(\mu_{bj}^2+e^{\ell_{bj}}-1-\ell_{bj}),\quad L=L_{\rm rec}+\beta D_{\rm KL}.
$$
$$
\bar a_t=\frac{\sum_{s:\,0\le t-s<K}w_{t-s}\,\hat a^{(s)}_{t-s}}{\sum_{s:\,0\le t-s<K}w_{t-s}}.
$$
''',
'1. Reparameterization отделяет случайный epsilon от trainable mu/logvar. Поэтому autograd может передавать градиент через sampled z. Берём exp(logvar/2), поскольку logvar — логарифм **дисперсии**, а не standard deviation.\n\n2. KL diagonal Gaussian к standard normal получается из Gaussian log densities. Сумма по latent dimensions предшествует среднему по batch. При mu=0 и logvar=0 каждое слагаемое равно нулю. Beta согласует масштаб regularization с reconstruction.\n\n3. Masked L1 делится на число валидных скалярных действий, а не на размер всего padded tensor. Если заполнить padding любыми числами, корректно masked loss не изменится; posterior тоже не должен использовать padding.\n\n4. Ensemble индексируется абсолютным временем t. Chunk, выданный в s, содержит нужное действие на позиции t−s. Сначала выбираем совпадающие времена, затем нормируем weights.\n\n**Вручную:** mu=1, variance=1 в одной latent dimension дают KL=0.5. Действия 2 и 10 с weights 1 и 3 дают ensemble=8.',
'1. Reparameterization separates random epsilon from trainable mu/logvar, allowing gradients through sampled z. Use exp(logvar/2): logvar represents variance, not standard deviation.\n\n2. Diagonal-Gaussian KL follows from Gaussian log densities. Sum latent dimensions before taking the batch mean. At mu=0, logvar=0 every term vanishes. Beta balances regularization and reconstruction scales.\n\n3. Divide masked L1 by valid scalar-action count, not padded-tensor size. Arbitrary padding values must not change correctly masked loss, and the posterior must also ignore padding.\n\n4. Ensemble by absolute time t. A chunk issued at s contributes index t−s. Select matching times before normalizing weights.\n\n**By hand:** mu=1 and variance=1 in one latent dimension give KL=0.5. Actions 2 and 10 with weights 1 and 3 ensemble to 8.',
[('B, K, Dₐ','batch, chunk horizon, action dimension','actions: [B,K,Dₐ]'),('μ, ℓ, z','posterior mean, log variance, latent','[B,Z]'),('m, β','valid-step mask и KL weight','[B,K], скаляр')],
[('B, K, Dₐ','batch, chunk horizon, action dimension','actions: [B,K,Dₐ]'),('μ, ℓ, z','posterior mean, log variance, latent','[B,Z]'),('m, β','valid-step mask and KL weight','[B,K], scalar')],
'''
manual_mu = torch.tensor(1.); manual_logvar = torch.tensor(0.)
manual_kl = 0.5 * (manual_mu.square() + manual_logvar.exp() - 1 - manual_logvar)
manual_ensemble = (torch.tensor([2., 10.]) * torch.tensor([1., 3.])).sum() / 4
print('KL:', manual_kl.item(), 'ensemble:', manual_ensemble.item())
assert manual_kl.item() == 0.5 and manual_ensemble.item() == 8.
'''),
}


def math_cells(slug, language_index, definition=None):
    item = PAPER_MATH[slug] if definition is None else definition
    ru = language_index == 0
    notation = '| ' + ('Обозначение | Смысл | Форма / размер |' if ru else 'Symbol | Meaning | Shape / size |')
    notation += '\n| --- | --- | --- |\n'
    notation += '\n'.join('| ' + ' | '.join(row) + ' |' for row in item['symbols'][language_index])
    return [
        ('markdown', ('## Обозначения и размеры\n\n' if ru else '## Notation and shapes\n\n') + notation),
        ('markdown', ('## Математика по шагам\n\n' if ru else '## Mathematics step by step\n\n') + item['equations'] + '\n\n' + item['explanation'][language_index]),
    ]

# Introductory lessons deliberately use a smaller mathematical step than paper studies.
BASIC_MATH = {
'01-training': (r'L=\frac1N\sum_i(\hat y_i-y_i)^2,\quad \hat y_i=wx_i+b,\quad \frac{\partial L}{\partial w}=\frac2N\sum_i(\hat y_i-y_i)x_i,\quad w\leftarrow w-\eta\nabla_wL.',
 'N — число примеров, w и b — параметры прямой, η — learning rate. Ошибка (prediction−target) задаёт знак поправки, x масштабирует вклад примера. При x=2, y=5, w=1, b=0 имеем prediction=2, loss=9 и gradient w=−12. Шаг η=0.1 меняет w на 2.2. В многомерной модели backward применяет тот же chain rule ко всем слоям. AdamW использует историю градиентов, поэтому его шаг не равен этой простой SGD-формуле.',
 'N is the example count, w/b the line parameters, and η the learning rate. The prediction error sets the update direction and x scales each contribution. With x=2, y=5, w=1, b=0: prediction=2, loss=9, and w gradient=−12. SGD with η=0.1 updates w to 2.2. Backward applies the same chain rule through multilayer models. AdamW uses gradient history, so its update differs from this plain SGD rule.'),
'02-data': (r'L=-\frac{\sum_{b,t}m_{bt}\log p(y_{bt}\mid x)}{\max(1,\sum_{b,t}m_{bt})}.',
 'Маска m равна 1 только на supervised токенах. Числитель суммирует их negative log probabilities, знаменатель считает именно supervised позиции. Padding не должен разбавлять loss. attention_mask действует внутри модели на контекст, а loss mask — на цель обучения: это разные операции. ignore_index=−100 реализует исключение target positions в CrossEntropyLoss.',
 'Mask m is one only for supervised tokens. Sum their negative log-probabilities and divide by supervised-position count; padding must not dilute loss. attention_mask controls context inside the model, while a loss mask controls supervision. CrossEntropyLoss ignore_index=−100 excludes target positions.'),
'03-sft': (r'\log p(y\mid x)=\sum_{t=1}^{T}\log p(y_t\mid x,y_{<t}),\quad p_k=\frac{e^{z_k}}{\sum_j e^{z_j}},\quad \frac{\partial(-\log p_y)}{\partial z_k}=p_k-\mathbf1_{k=y}.',
 'Вероятность последовательности раскладывается по chain rule. Для каждого токена модель выдаёт logits z по словарю, softmax превращает их в probabilities. Cross entropy увеличивает score правильного класса относительно остальных. Для causal LM logits позиции t сравнивают с target t+1; в response-only SFT слагаемые prompt исключаются маской. При равных logits loss одного токена равен log(vocab_size).',
 'The probability chain rule factors a sequence into next-token terms. Vocabulary logits z become probabilities through softmax. Cross entropy favors the correct class relative to alternatives. Causal-LM logits at t supervise target t+1; response-only SFT masks prompt terms. Equal logits give per-token loss log(vocab_size).'),
'04-lora': (r'\Delta W=\frac\alpha rBA,\quad A\in\mathbb R^{r\times d_{in}},\quad B\in\mathbb R^{d_{out}\times r},\quad P=r(d_{in}+d_{out}).',
 'r — rank адаптера, α/r — scale, P — число обучаемых параметров двух матриц. W0 остаётся frozen. Сначала x умножается на Aᵀ, затем на Bᵀ; результат складывается с base output. При B=0 обновление функции нулевое, но gradient B обычно ненулевой. Подробный chain-rule вывод и merge разобраны в подборке статей LoRA.',
 'r is adapter rank, α/r its scale, and P the trainable parameter count. W0 stays frozen. Multiply x by Aᵀ then Bᵀ and add the base output. At B=0 the function update vanishes but B’s gradient usually does not. The LoRA paper study derives gradients and merging.'),
'05-grpo': (r'A_i=\frac{r_i-\bar r}{\max(\sigma_r,\epsilon)},\quad \rho_i=e^{\ell_i-\ell_i^{old}},\quad L=-\mathbb E\min(\rho_iA_i,\operatorname{clip}(\rho_i,1-c,1+c)A_i).',
 'Rewards r сравниваются внутри группы одного prompt. A показывает относительное качество ответа. Ratio ρ сравнивает текущую policy с rollout policy; c задаёт clipping radius. Это учебный surrogate без KL. Полный разбор token masks, reference и усреднения по ответам находится в DeepSeekMath/GRPO.',
 'Compare rewards within one prompt group. A measures relative response quality; ρ compares current and rollout policies; c is the clip radius. This introductory surrogate omits KL. See DeepSeekMath/GRPO for masks, the reference, and response-level averaging.'),
'06-preferences': (r'L_{DPO}=-\log\sigma(\beta[(\ell_w-\ell_l)-(\ell_w^{ref}-\ell_l^{ref})]),\quad D_{KL}(p_T\|p_S)=\sum_k p_T(k)\log\frac{p_T(k)}{p_S(k)}.',
 'DPO использует chosen/rejected sequence log probabilities и frozen reference. Distillation сравнивает distributions teacher и student; порядок KL важен. В F.kl_div первым аргументом передают student log probabilities, вторым — teacher probabilities. Temperature применяется к обоим logits, а множитель T² компенсирует масштаб градиента в стандартной logit-distillation постановке.',
 'DPO uses chosen/rejected sequence log-probabilities and a frozen reference. Distillation compares teacher and student distributions; KL order matters. F.kl_div takes student log-probabilities first and teacher probabilities second. Apply temperature to both logits; T² compensates gradient scale in the usual logit-distillation objective.'),
'07-exploration': (r'r^{total}_t=r^{task}_t+\beta r^{intrinsic}_t,\qquad r^{toy}_t=\left(1+\sum_{j\in NN_t}\frac{c}{d_j^2+c}\right)^{-1/2}.',
 'Task reward измеряет выполнение задачи, intrinsic reward — выбранный сигнал новизны. В учебной формуле d_j — расстояния до соседей в памяти эпизода, c сглаживает similarity. Повторы увеличивают similarity и уменьшают bonus. Это специально упрощённый episodic bonus, а не точная формула или полная система NGU.',
 'Task reward measures task success; intrinsic reward supplies a chosen novelty signal. Here d_j are distances to episodic-memory neighbors and c smooths similarity. Repetitions increase similarity and reduce the bonus. This is deliberately a toy episodic bonus, not the exact formula or complete NGU system.'),
'08-vlm': (r'v=\operatorname{Pool}(\operatorname{PatchEncoder}(I)),\quad h=[v;e(text)],\quad p=\operatorname{softmax}(Wh+b).',
 'I имеет форму [B,3,H,W]. Patch encoder выдаёт карту признаков, pooling — [B,Dv], text embedding — [B,Dt]. Concatenate даёт [B,Dv+Dt]; Linear переводит в logits классов. Это классификатор fusion для изучения image dependence. Генеративная VLM требует token sequence, causal loss и родной processor.',
 'I is [B,3,H,W]. Patch encoding yields a feature map, pooling [B,Dv], and text embedding [B,Dt]. Concatenation gives [B,Dv+Dt], then Linear produces class logits. This fusion classifier studies image dependence; generative VLMs need token sequences, causal loss, and native processors.'),
'09-vla': (r'\tilde a=(a-\mu)/\sigma,\quad L=\frac{\sum_{b,k,d}m_{bk}(\hat a_{bkd}-\tilde a_{bkd})^2}{D_a\sum_{b,k}m_{bk}},\quad a_{physical}=\sigma\hat a+\mu.',
 'Действия имеют форму [B,K,Da]: batch, horizon и координаты. μ/σ считают только по train и валидным шагам; σ ограничивают снизу для постоянных координат. Loss нормируется количеством валидных scalar actions. После inference нужно вернуть исходные единицы и порядок координат. Здесь masked MSE, а не универсальный loss всех VLA.',
 'Actions are [B,K,Da]: batch, horizon, coordinates. Compute μ/σ on valid training steps only and clamp σ for constant coordinates. Normalize loss by valid scalar-action count. Inference must restore original units and coordinate order. This masked MSE is not every VLA policy’s objective.'),
'10-world': (r'\hat s_{t+1}=f_\theta(s_t,a_t),\quad L=\mathbb E\|f_\theta(s_t,a_t)-s_{t+1}\|^2,\quad \hat s_{t+2}=f_\theta(\hat s_{t+1},a_{t+1}).',
 'На обучении вход — настоящее s_t. В rollout следующий вход — prediction, поэтому ошибки могут менять distribution входов. One-step MSE и multi-step rollout MSE измеряют разные свойства. Для latent/probabilistic world models loss может включать reconstruction, reward, continuation и KL; этот урок рассматривает только простую state dynamics.',
 'Training uses true s_t; rollouts feed predictions back, so errors can shift the input distribution. One-step MSE and multistep rollout MSE measure different properties. Latent/probabilistic world-model objectives may also include reconstruction, rewards, continuation, and KL; this lesson isolates state dynamics.'),
'11-architecture': (r'h=x+F_\theta(\operatorname{LN}(x)),\qquad \frac{\partial h}{\partial x}=I+\frac{\partial F_\theta(\operatorname{LN}(x))}{\partial x}.',
 'Residual требует одинаковых shapes x и F(x). Identity-путь даёт отдельную ветвь градиента, но не гарантирует отсутствие exploding/vanishing gradients во всей сети. LayerNorm нормирует последнюю размерность: среднее и variance считаются по features внутри позиции, а не по batch. При анализе блока проверяйте shapes и масштабы activation/gradient.',
 'Residual addition requires matching x and F(x) shapes. The identity contributes a separate gradient branch without guaranteeing global gradient stability. LayerNorm normalizes features within a position, not across the batch. Check shapes and activation/gradient scales when analyzing blocks.'),
'12-loops': (r'h_{s+1}=f_\theta(h_s),\quad h_S=f_\theta^{\circ S}(h_0),\quad P(S)=P_{core}.',
 'Один набор θ используется S раз, поэтому уникальные параметры не растут с S. Число операций обычно растёт с глубиной, а activation memory зависит от backward/checkpointing. Градиенты суммируют влияние всех применений shared weights. Universal Transformers в подборке статей выводит эту сумму и показывает числовой пример full versus truncated backward.',
 'One θ set is reused S times, keeping unique parameter count fixed. Compute generally grows with depth; activation memory depends on backward/checkpointing. Gradients combine every shared-weight application. The Universal Transformers study derives this sum and demonstrates full versus truncated backward numerically.'),
'13-moe': (r'p=\operatorname{softmax}(W_rx),\quad j=\arg\max_i p_i,\quad y=E_j(x).',
 'Router выдаёт probabilities по экспертам. Учебный top-1 dispatcher выбирает один эксперт, но argmax не передаёт обычный gradient через индекс выбора. Поэтому показанный код нужен для анализа routing/usage, а не является полноценным differentiable MoE trainer. Реальные схемы добавляют routing weights, балансировку, capacity и корректную обработку dropped tokens.',
 'The router outputs expert probabilities. This toy top-1 dispatcher selects one expert, but ordinary gradients do not pass through the argmax index. It studies routing/usage rather than complete differentiable MoE training. Real schemes add routing weights, balancing, capacity, and dropped-token handling.'),
'14-research': (r'\Delta=\max_{i\le k}|f(x)_i-f(x_{\le k},x^{new}_{>k})_i|.',
 'Меняем только будущее и измеряем ранние outputs. Для детерминированной causal модели Δ должен быть близок к нулю с учётом precision. Для проверки нужны eval или контролируемый RNG, иначе dropout создаёт случайную разницу. Это тест причинности, не оценка полезности или generalization модели.',
 'Modify only future inputs and compare earlier outputs. A deterministic causal model should give Δ near zero within precision tolerance. Use eval or controlled RNG; otherwise dropout creates random differences. This tests causality, not usefulness or generalization.'),
'15-resources': (r'M_{FP32,AdamW}\approx(4+4+4+4)P=16P\;\mathrm{bytes},\qquad t_{compute}\approx N_{steps}\,\operatorname{median}(t_{step}).',
 'Четыре FP32-слагаемых — параметры, gradients и два момента Adam. Активации, buffers, model loading и некоторые master weights сюда не входят: это baseline, не peak memory. Время измеряется после warmup на том же устройстве и конфигурации. Отдельно добавляются data loading, validation, checkpoints и compilation.',
 'The four FP32 terms are parameters, gradients, and Adam’s two moments. Activations, buffers, loading, and possible master weights are excluded: this is a baseline, not peak memory. Measure post-warmup steps on the same hardware/configuration, then account separately for loading, validation, checkpoints, and compilation.'),
'16-inference': (r'\Delta_{reload}=\max|f_\theta(x)-f_{\theta^{loaded}}(x)|.',
 'При одинаковой архитектуре, весах, входе и deterministic eval outputs после загрузки должны совпасть в пределах precision. eval переключает поведение dropout/нормализаций, no_grad отключает запись графа: это независимые настройки. Weight round-trip не проверяет optimizer/scheduler/RNG resume.',
 'Matching architecture, weights, inputs, and deterministic eval should give reload outputs equal within precision tolerance. eval changes dropout/normalization behavior; no_grad disables graph recording. These are independent. Weight round trips do not test optimizer/scheduler/RNG resume.'),
}


def basic_math(slug, language_index):
    formula, ru, en = BASIC_MATH[slug]
    return ('## Математическая опора\n\n' if language_index == 0 else '## Mathematical foundation\n\n') + '$$\n' + formula + '\n$$\n\n' + [ru, en][language_index]
