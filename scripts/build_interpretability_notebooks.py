"""Mechanistic-interpretability studies with controlled ground truth and interventions.
All code is original, offline and CPU-sized; none claims to recover a pretrained LLM circuit.
"""
from pathlib import Path
try:
    from .build_paper_notebooks import build as build_studies, step
    from .notebook_mathematics import entry
except ImportError:
    from build_paper_notebooks import build as build_studies, step
    from notebook_mathematics import entry

ROOT = Path(__file__).resolve().parents[1] / 'models-at-home/notebooks/interpretability'
STUDIES = []


def study(slug, title, year, authors, url, names, goals, context, formula, derivation, symbols, steps, exercises, answers, scope, numeric, prerequisite):
    details = entry(formula, *derivation, *symbols, numeric)
    STUDIES.append(dict(slug=slug,title=title,year=year,authors=authors,url=url,name=names,goal=goals,
        context=context,math=goals,math_detail=details,steps=steps,exercises=exercises,answers=answers,
        scope=scope,prerequisite=prerequisite,topic='interpretability',section='/builder'))


study('01-residual-circuits','A Mathematical Framework for Transformer Circuits',2021,'Elhage et al.',
'https://transformer-circuits.pub/2021/framework/index.html',
['Residual stream: QK, OV и вклад в logits','Residual stream: QK, OV, and logit contributions'],
['Разделить routing и передаваемую информацию, проверить logit decomposition и влияние final LayerNorm.',
 'Separate routing from transferred information; test logit decomposition and final LayerNorm effects.'],
['Residual stream — общий канал, в который блоки добавляют результаты. В attention QK определяет, откуда читается информация, а OV — какое преобразование values записывается обратно. Яркая attention heatmap сама по себе ничего не говорит о том, насколько полезен переданный вектор для нужного output.\n\nВ этом уроке матрицы маленькие и известны. Сначала проверяем точную алгебру, затем deliberately нарушаем предпосылку линейности через final LayerNorm. Это помогает различать математическое разложение и причинный эффект удаления блока.',
 'The residual stream is a shared communication channel receiving block outputs. QK controls where information is read; OV determines how values are written back. A bright attention heatmap alone does not establish useful information transfer to an output.\n\nSmall known matrices let us test exact algebra before deliberately violating linearity assumptions using final LayerNorm. This distinguishes mathematical decomposition from causal block-removal effects.'],
r'''
$$
R=R_0+\sum_h H_h,\quad H_h=A_hR_0W_V^hW_O^h,\quad Z=RW_U.
$$
$$
C_{OV}^h=EW_V^hW_O^hW_U,\qquad
C_{QK}^h=\frac{EW_Q^h(W_K^h)^\top E^\top}{\sqrt D}.
$$
''',
['1. Сначала QK выдаёт scores, а causal softmax превращает их в A. Даже если C_OV известна, attention weights зависят от входа: вся модель не становится линейной.\n\n2. При фиксированном residual и линейном unembedding logits складываются точно. Для logit difference между токенами a и b используем направление W_U[:,a]−W_U[:,b].\n\n3. LayerNorm зависит от среднего и дисперсии **суммарного** residual. Нельзя складывать LN каждого компонента отдельно. Для одного фиксированного forward можно центрировать каждый компонент и делить на общий denominator, полученный из полной суммы. При ablation denominator изменится; такая direct attribution не равна total causal effect.\n\nЧисловой пример: residual [1,2], added head [3,−1], readout [2,−1] дают вклад головы 7 и суммарный output 7.',
 '1. QK produces scores; causal softmax forms A. Even with known C_OV, attention depends on input, so the full model is not linear.\n\n2. A fixed residual followed by linear unembedding gives exact additive logits. For logit difference a−b use W_U[:,a]−W_U[:,b].\n\n3. LayerNorm depends on the mean/variance of the **total** residual. Adding separately normalized components is wrong. For one fixed forward, center each component and divide by the shared full-residual denominator. Ablation changes that denominator; direct attribution is therefore not a total causal effect.\n\nNumerical example: residual [1,2], head [3,−1], readout [2,−1] give head contribution 7 and total output 7.'],
[[('R₀, E','residual и token embeddings','[T,D], [V,D]'),('A, Wᵥ, Wₒ','attention и OV матрицы','[T,T], [D,D], [D,D]'),('Wᵤ, Z','unembedding и logits','[D,V], [T,V]')],
 [('R₀, E','residual and embeddings','[T,D], [V,D]'),('A, Wᵥ, Wₒ','attention and OV matrices','[T,T], [D,D], [D,D]'),('Wᵤ, Z','unembedding and logits','[D,V], [T,V]')]],
[step('Шаг 1. Проверяем QK/OV lookup на уровне токенов и обычный forward.','Step 1. Check token-space QK/OV lookups against a normal forward.', '''
 V, D = 6, 4
 E = torch.randn(V, D); ids = torch.tensor([1, 3, 2, 1]); residual = E[ids]
 Wq, Wk, Wv, Wo = [torch.randn(D, D) / D**0.5 for _ in range(4)]
 Wu = torch.randn(D, V)
 scores = residual @ Wq @ (residual @ Wk).T / D**0.5
 token_qk = E @ Wq @ Wk.T @ E.T / D**0.5
 assert torch.allclose(scores, token_qk[ids][:, ids], atol=1e-5)
 A = scores.masked_fill(torch.triu(torch.ones(4,4,dtype=torch.bool),1), float('-inf')).softmax(-1)
 head = A @ residual @ Wv @ Wo
 token_ov = E @ Wv @ Wo @ Wu
 assert torch.allclose(head @ Wu, A @ token_ov[ids], atol=1e-5)
 print('QK and OV identities: OK')
 '''),step('Шаг 2. Разлагаем logit difference по residual-компонентам.','Step 2. Decompose a logit difference over residual components.', '''
 second = torch.randn_like(head) * 0.2
 parts = [residual, head, second]
 total = sum(parts)
 components = torch.stack([part @ Wu for part in parts])
 assert torch.allclose(components.sum(0), total @ Wu, atol=1e-5)
 differences = components[:, -1, 0] - components[:, -1, 1]
 plt.bar(['embedding','head 1','head 2'], differences.tolist(), color=['gray','#d73535','#e9a3a3'])
 plt.ylabel('direct logit difference contribution'); plt.show()
 '''),step('Шаг 3. Показываем, почему final LayerNorm нельзя применить к каждому компоненту независимо.','Step 3. Show why final LayerNorm cannot be independently applied to each component.', '''
 actual = F.layer_norm(total, (D,)) @ Wu
 naive = sum(F.layer_norm(part, (D,)) @ Wu for part in parts)
 denominator = (total.var(-1, unbiased=False, keepdim=True) + 1e-5).sqrt()
 fixed_scale = sum(((part - part.mean(-1,keepdim=True)) / denominator) @ Wu for part in parts)
 print('naive LN decomposition error:', (actual-naive).abs().max().item())
 assert not torch.allclose(actual, naive)
 assert torch.allclose(actual, fixed_scale, atol=1e-5)
 ''')],
['1. Обнулите Wv, оставив A прежней.\n2. Удалите head и сравните direct contribution с изменением logits после LN.\n3. Добавьте bias unembedding: куда его отнести?',
 '1. Zero Wv while preserving A.\n2. Ablate a head and compare direct contribution with post-LN logit change.\n3. Add unembedding bias: where should it be counted?'],
['Та же heatmap при нулевых values не передаёт прежнюю информацию. Ablation меняет нормировку и downstream computation. Bias добавляется один раз; нельзя прибавлять его к каждой ветви decomposition.',
 'Identical attention with zero values no longer transfers the same information. Ablation changes normalization/downstream computation. Count unembedding bias once, not once per component.'],
['Известный attention-only circuit и фиксированный forward; не обнаружение circuit в pretrained LLM.', 'Known attention-only circuit and fixed-forward identities; not pretrained-LLM circuit discovery.'],
'''
r0=torch.tensor([1.,2.]); addition=torch.tensor([3.,-1.]); readout=torch.tensor([2.,-1.])
assert addition @ readout == 7 and (r0+addition) @ readout == 7
print('direct head contribution:', (addition@readout).item())
''', ['Attention, LayerNorm и умножение матриц.','Attention, LayerNorm, and matrix multiplication.'])

study('02-induction','In-context Learning and Induction Heads',2022,'Olsson et al.',
'https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html',
['Induction heads: механизм [A][B]…[A] → [B]','Induction heads: the [A][B]…[A] → [B] mechanism'],
['Собрать контролируемый previous-token → matching circuit, проверить causal mask, ablation и permutation control.',
 'Construct a controlled previous-token/matching circuit and test causality, ablation, and a permutation control.'],
['Induction pattern связывает повтор токена с продолжением его предыдущего появления. Previous-token head может записать информацию о предыдущем токене в позицию следующего. Следующий head сопоставляет текущий token с этой записью и читает value следующего токена.\n\nМы строим этот алгоритм вручную на one-hot representations: это известная ground truth, а не свидетельство того, что случайная модель или любой attention head самостоятельно выучил induction.',
 'Induction relates a repeated token to the continuation after its earlier occurrence. A previous-token head can write the preceding token into the next position; another head matches the current token to that record and reads the following token’s value.\n\nWe hand-construct the mechanism with one-hot representations, establishing known ground truth rather than claiming any random model/head has learned induction.'],
r'''
$$
k_j=e(x_{j-1}),\quad q_i=e(x_i),\quad v_j=e(x_j),\qquad
A_{ij}=\operatorname{softmax}_j(\gamma q_i^\top k_j+M_{ij}).
$$
''',
['One-hot dot product равен 1 для одинаковых токенов и 0 для разных. Поэтому query A совпадает с key в позиции B, где сохранён предыдущий A. Causal mask запрещает j>i; в первой позиции оставляем безопасный разрешённый slot. При большом конечном γ weights близки, но не равны hard argmax.\n\nЭто не просто copy-head: если сравнивать query с текущим token в key, механизм будет копировать A, а не его продолжение B. Перестановка словаря проверяет алгоритмический pattern вместо специальных свойств букв.',
 'One-hot dot products are one for equal tokens and zero otherwise. Query A thus matches the key at B’s position, which stores preceding A. Mask j>i; retain a safe first-position slot. Large finite γ approximates rather than equals hard argmax.\n\nMatching keys to current tokens instead would copy A, not its continuation B. A vocabulary permutation tests the algorithmic pattern rather than special properties of named symbols.'],
[[('e(x), γ','one-hot и score scale','[V], скаляр'),('Q, K, V','текущие, предыдущие и value токены','[T,V]'),('A','causal attention','[T,T]')],
 [('e(x), γ','one-hot and score scale','[V], scalar'),('Q, K, V','current, previous, value tokens','[T,V]'),('A','causal attention','[T,T]')]],
[step('Шаг 1. Строим previous-token запись и induction attention.','Step 1. Build the previous-token record and induction attention.', '''
 vocab = 7
 ids = torch.tensor([1,2,3,4,1]) # A B C D A
 onehot = F.one_hot(ids,vocab).float()
 previous_head = torch.zeros(len(ids),len(ids))
 previous_head[torch.arange(1,len(ids)),torch.arange(len(ids)-1)] = 1
 keys = previous_head @ onehot
 def induce(tokens, keys):
     mask = torch.triu(torch.ones(len(tokens),len(tokens),dtype=torch.bool),1)
     weights = (12 * tokens @ keys.T).masked_fill(mask,float('-inf')).softmax(-1)
     return weights @ tokens, weights
 output, weights = induce(onehot,keys)
 assert output[-1].argmax().item() == 2 and weights[-1,1] > 0.99
 assert torch.equal(weights.triu(1),torch.zeros_like(weights))
 plt.imshow(weights,cmap='Reds');plt.xlabel('key position');plt.ylabel('query position');plt.colorbar();plt.show()
 '''),step('Шаг 2. Ablation предыдущей записи ломает нужное продолжение.','Step 2. Ablating the previous-token record breaks the continuation.', '''
 wrong_output, wrong_weights = induce(onehot,onehot)
 assert wrong_output[-1].argmax().item() == 1
 print('induction continuation:', output[-1].argmax().item(), 'current-token copy:', wrong_output[-1].argmax().item())
 # No previous A means there is no unique induction match; do not invent one.
 unique = F.one_hot(torch.tensor([1,2,3,4,5]),vocab).float()
 no_repeat,_ = induce(unique,previous_head@unique)
 print('no-repeat max probability:', no_repeat[-1].max().item())
 '''),step('Шаг 3. Меняем все имена токенов согласованно.','Step 3. Consistently rename every token.', '''
 permutation = torch.tensor([6,4,1,5,3,0,2])
 renamed = F.one_hot(permutation[ids],vocab).float()
 renamed_output,_ = induce(renamed,previous_head@renamed)
 assert renamed_output[-1].argmax().item() == permutation[2].item()
 print('permutation control: OK')
 ''')],
['1. Уменьшите γ и измерьте probability B.\n2. Повторите A несколько раз с разными continuations.\n3. Запретите future и убедитесь, что будущий B не помогает раннему запросу.',
 '1. Reduce γ and measure B probability.\n2. Repeat A with different continuations.\n3. Ensure a future B cannot help an earlier query.'],
['Маленький scale делает matching мягче. При нескольких совпадениях нужен механизм выбора/смеси; этот circuit не решает неоднозначность автоматически. Маска проверяется по выходам, а не только наличием треугольника в коде.',
 'Small scales soften matching. Multiple matches require a selection/mixture mechanism; this circuit does not automatically resolve ambiguity. Test causal outputs as well as the mask’s shape.'],
['Ручная конструкция двух операций, без обучения emergence или анализа pretrained Transformer.', 'Hand-constructed two-operation circuit; no emergence training or pretrained-transformer analysis.'],
'''
manual_sequence=['A','B','C','A']
manual_query=manual_sequence[-1]
manual_following=[manual_sequence[j+1] for j in range(len(manual_sequence)-2) if manual_sequence[j]==manual_query]
assert manual_following==['B'];print('earlier continuation:',manual_following)
''', ['Attention и residual stream.','Attention and residual streams.'])

study('03-tuned-lens','Eliciting Latent Predictions from Transformers with the Tuned Lens',2023,'Belrose et al.',
'https://arxiv.org/abs/2303.08112',
['Logit lens и tuned lens: опасность смены базиса','Logit lens and tuned lens: basis mismatch'],
['Сравнить raw unembedding с обучаемым affine translator на held-out representations.', 'Compare raw unembedding with a learned affine translator on held-out representations.'],
['Logit lens проецирует промежуточное представление через выходной decoder модели. Но промежуточный basis может отличаться от последнего. Tuned lens обучает affine translator для приближения final output distribution.\n\nЗдесь frozen teacher — известное вращение, final normalization и readout. Translator учится на одном наборе векторов и оценивается на другом. Это controlled alignment experiment, а не чтение «убеждений» настоящей LLM.',
 'A logit lens decodes intermediate representations with the final decoder. Intermediate coordinates can differ from the final basis; a tuned lens learns an affine translator to approximate final output distributions.\n\nOur frozen teacher is a known rotation, final normalization, and readout. Fit the translator on one vector set and evaluate on another. This is controlled alignment, not reading a real LLM’s “beliefs”.'],
r'''
$$
p_T=\operatorname{softmax}(\operatorname{LN}(hR)W_U),\quad
p_{lens}=\operatorname{softmax}(\operatorname{LN}(hA+b)W_U),\quad L=D_{KL}(p_T\|p_{lens}).
$$
''',
['KL сравнивает distributions, а не argmax labels. Teacher probabilities detached: обучение не должно менять исследуемую модель. Raw lens соответствует A=I,b=0. Если basis повернут, raw lens может выдавать неверную картину, хотя final модель остаётся той же.\n\nУменьшение held-out KL подтверждает predictive alignment translator в этой постановке. Оно не доказывает, что decoded feature причинно используется original computation. Для этого нужны interventions, рассматриваемые далее.',
 'KL compares distributions rather than argmax labels. Detach teacher probabilities: fitting a lens must not change the studied model. A raw lens uses A=I,b=0 and may mislead under a basis rotation.\n\nReduced held-out KL establishes predictive translator alignment here, not causal use of a decoded feature. That requires interventions studied next.'],
[[('h, R','intermediate states и fixed rotation','[B,D], [D,D]'),('A, b','translator','[D,D], [D]'),('pT, pLens','distributions по output tokens','[B,V]')],
 [('h, R','intermediate states and fixed rotation','[B,D], [D,D]'),('A, b','translator','[D,D], [D]'),('pT, pLens','output-token distributions','[B,V]')]],
[step('Шаг 1. Создаём teacher и independent train/test split.','Step 1. Create a frozen teacher and an independent train/test split.', '''
 D,V=6,5
 hidden=torch.randn(256,D); train,test=hidden[:192],hidden[192:]
 rotation=torch.linalg.qr(torch.randn(D,D)).Q
 unembed=torch.randn(D,V)
 def decode(h):return F.layer_norm(h,(D,))@unembed
 def teacher(h):return decode(h@rotation).softmax(-1).detach()
 translator=nn.Linear(D,D)
 with torch.no_grad():translator.weight.copy_(torch.eye(D));translator.bias.zero_()
 def kl(h,tuned):
     logits=decode(translator(h) if tuned else h)
     return F.kl_div(logits.log_softmax(-1),teacher(h),reduction='batchmean')
 raw=kl(test,False).item();print('raw held-out KL:',raw)
 '''),step('Шаг 2. Учим только translator и оцениваем на test.','Step 2. Fit only the translator and evaluate held-out KL.', '''
 frozen_rotation=rotation.clone();frozen_unembed=unembed.clone()
 optimizer=torch.optim.Adam(translator.parameters(),lr=0.04)
 history=[]
 for iteration in range(220):
     loss=kl(train,True);optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step();history.append(loss.item())
 tuned=kl(test,True).item()
 assert tuned<raw and torch.equal(rotation,frozen_rotation) and torch.equal(unembed,frozen_unembed)
 plt.bar(['raw lens','tuned lens'],[raw,tuned],color=['gray','#d73535']);plt.ylabel('held-out KL to teacher');plt.show()
 print('tuned held-out KL:',tuned)
 '''),step('Шаг 3. Проверяем, что KL не равен accuracy или causal importance.','Step 3. Check that KL differs from accuracy and causal importance.', '''
 with torch.no_grad():
     raw_agreement=(decode(test).argmax(-1)==teacher(test).argmax(-1)).float().mean()
     tuned_agreement=(decode(translator(test)).argmax(-1)==teacher(test).argmax(-1)).float().mean()
 print('argmax agreement raw/tuned:',raw_agreement.item(),tuned_agreement.item())
 # A probe can decode a coordinate that the original readout does not use.
 irrelevant=torch.randn(64,1)
 extended=torch.cat([test,irrelevant],-1)
 changed=extended.clone();changed[:,-1]+=100
 assert torch.equal(extended[:,-1],irrelevant[:,0])
 assert torch.equal(decode(extended[:,:D]@rotation),decode(changed[:,:D]@rotation))
 print('The extra coordinate is perfectly readable, yet changing it does not affect this teacher.')
 ''')],
['1. Учите translator только на 4 примерах и проверьте held-out KL.\n2. Уберите final LN согласованно в teacher и lens.\n3. Объясните, какой эксперимент нужен для causal claim.',
 '1. Fit only four vectors and evaluate held-out KL.\n2. Remove final LN consistently from teacher and lens.\n3. Specify an experiment needed for a causal claim.'],
['Проба может переобучаться. Decoder convention должен совпадать с original model. Для причинного утверждения меняйте соответствующее представление и измеряйте контролируемое изменение поведения, с negative controls.',
 'A probe can overfit. Decoder conventions must match the studied model. Causal claims need representation interventions and controlled behavioral measurements with negative controls.'],
['Affine lens на синтетических frozen states; не pretrained language model, не reproduction всех методов статьи.', 'Affine lens on synthetic frozen states; not a pretrained LM or reproduction of every paper method.'],
'''
p=torch.tensor([0.25,0.75]);same=F.kl_div(p.log(),p,reduction='sum')
assert abs(same.item())<1e-6;print('KL of identical distributions:',same.item())
''', ['Residual stream, softmax и KL.','Residual streams, softmax, and KL.'])

study('04-activation-patching','Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 small',2022,'Wang et al.',
'https://arxiv.org/abs/2211.00593',
['Activation patching: clean, corrupt и negative controls','Activation patching: clean, corrupt, and negative controls'],
['Обучить маленькую модель и сравнить targeted patch, control patch, wrong cache и ablation.',
 'Train a small model and compare targeted/control patches, a wrong cache, and ablation.'],
['Activation patching переносит внутреннюю активацию из clean forward в corrupted forward и измеряет изменение нужного поведения. Важно заранее определить задачу, metric и способ corruption. Патч всего состояния почти тривиально восстанавливает вычисление; исследовательская ценность — в ограниченных sites и хороших controls.\n\nМодель ниже учится классифицировать знак signal, игнорируя independent nuisance. Их пути именованы и известны: мы можем проверить метод на ground truth. Это не IOI circuit GPT-2 и не восстановление результатов статьи. [Causal tracing в ROME](https://rome.baulab.info/) — связанное направление.',
 'Activation patching transfers an internal activation from a clean forward into a corrupted forward and measures behavioral change. Define task, metric, and corruption first. Patching the whole state can restore computation almost trivially; limited sites and good controls are more informative.\n\nOur model learns signal sign while ignoring independent nuisance; named paths provide known ground truth. This is not GPT-2’s IOI circuit or a reproduction of that result. [ROME causal tracing](https://rome.baulab.info/) is related.'],
r'''
$$
\Delta(x)=z_1(x)-z_0(x),\qquad
R_{patch}=\frac{\Delta(x_{corrupt};h_s\leftarrow h_s^{clean})-\Delta(x_{corrupt})}{\Delta(x_{clean})-\Delta(x_{corrupt})}.
$$
''',
['Числитель — восстановление metric после intervention. Знаменатель — исходный clean/corrupt gap. При малом gap нормировка неустойчива: такой пример надо исключить или выбрать другой metric. Score может быть вне [0,1], его не следует незаметно clip.\n\nПатч context служит negative control. Wrong cache должен вернуть исходный corrupt result. Zero ablation использует другую baseline и может оказаться off-distribution. Результат относится к выбранным prompt/data distribution и corruption, а не доказывает единственный глобальный circuit.',
 'The numerator measures intervention recovery; the denominator is the clean/corrupt gap. Near-zero gaps make normalization unstable. Scores can fall outside [0,1]; do not silently clip them.\n\nContext patches are negative controls; a wrong cache should reproduce the corrupt result. Zero ablation uses another, potentially off-distribution baseline. Conclusions depend on the chosen data/corruption, not a unique global circuit.'],
[[('z₁−z₀','выбранная logit difference','[B]'),('hₛ','активация patch site','[B,Dₛ]'),('Rpatch','нормированное восстановление','скаляр, не обязан лежать в [0,1]')],
 [('z₁−z₀','selected logit difference','[B]'),('hₛ','patch-site activation','[B,Dₛ]'),('Rpatch','normalized recovery','scalar, not necessarily in [0,1]')]],
[step('Шаг 1. Учим classifier на balanced signal/nuisance combinations.','Step 1. Train on balanced signal/nuisance combinations.', '''
 class TinyCircuit(nn.Module):
     def __init__(self):
         super().__init__();self.signal=nn.Identity();self.context=nn.Identity();self.readout=nn.Linear(2,2)
     def forward(self,x):
         return self.readout(torch.cat([self.signal(x[:,:1]),self.context(x[:,1:])],-1))
 model=TinyCircuit()
 data=torch.tensor([[-1.,-1.],[-1.,1.],[1.,-1.],[1.,1.]]).repeat(32,1)
 labels=(data[:,0]>0).long();optimizer=torch.optim.Adam(model.parameters(),lr=0.05)
 for iteration in range(180):
     loss=F.cross_entropy(model(data),labels);optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
 model.eval();assert (model(data).argmax(-1)==labels).all()
 '''),step('Шаг 2. Hooks снимаются через finally; caches не удерживают autograd graphs.','Step 2. Remove hooks in finally; caches must not retain autograd graphs.', '''
 def run(x,patch=None):
     cache={};handles=[]
     for name in ['signal','context']:
         def hook(module,args,output,name=name):
             replaced=patch[name] if patch and name in patch else output
             cache[name]=replaced.detach().clone();return replaced
         handles.append(getattr(model,name).register_forward_hook(hook))
     try:
         with torch.no_grad():logits=model(x)
         return (logits[0,1]-logits[0,0]).item(),cache
     finally:
         for handle in handles:handle.remove()
 clean=torch.tensor([[1.,1.]]);corrupt=torch.tensor([[-1.,-1.]])
 clean_score,clean_cache=run(clean);corrupt_score,corrupt_cache=run(corrupt)
 gap=clean_score-corrupt_score;assert abs(gap)>1e-6
 target,_=run(corrupt,{'signal':clean_cache['signal']})
 control,_=run(corrupt,{'context':clean_cache['context']})
 recovery=lambda score:(score-corrupt_score)/gap
 assert recovery(target)>0.9 and abs(recovery(control))<0.1
 plt.bar(['signal patch','context control'],[recovery(target),recovery(control)],color=['#d73535','gray']);plt.ylabel('normalized recovery');plt.show()
 '''),step('Шаг 3. Добавляем wrong-cache и zero-ablation controls.','Step 3. Add wrong-cache and zero-ablation controls.', '''
 wrong,_=run(corrupt,{'signal':corrupt_cache['signal']})
 zero,_=run(corrupt,{'signal':torch.zeros_like(clean_cache['signal'])})
 assert abs(wrong-corrupt_score)<1e-6
 assert not model.signal._forward_hooks and not model.context._forward_hooks
 print('clean/corrupt:',clean_score,corrupt_score,'zero recovery:',recovery(zero))
 print('Zero is outside the training support {-1,+1}; interpret that intervention carefully.')
 ''')],
['1. Сделайте nuisance коррелирующим с label на train, но не на test.\n2. Поменяйте metric с logits на probability.\n3. Проверьте несколько clean/corrupt пар и распределение recovery.',
 '1. Correlate nuisance with training labels but not test labels.\n2. Change the metric to probability.\n3. Evaluate several clean/corrupt pairs and the recovery distribution.'],
['Spurious feature может стать реальным механизмом модели. Probability saturation меняет чувствительность metric. Один удачный patch не даёт ни completeness, ни uniqueness; нужны held-out данные, controls и ограничения intervention.',
 'A spurious feature can become a real learned mechanism. Probability saturation changes sensitivity. One successful patch establishes neither completeness nor uniqueness; use held-out data, controls, and constrained interventions.'],
['Обученный маленький classifier с известными путями; не natural-language IOI и не GPT-2.', 'Trained tiny classifier with known paths; not natural-language IOI or GPT-2.'],
'''
manual_clean,manual_corrupt,manual_patch=4.,-4.,2.
manual_recovery=(manual_patch-manual_corrupt)/(manual_clean-manual_corrupt)
assert manual_recovery==0.75;print('recovery:',manual_recovery)
''', ['Logits, forward hooks и контролируемые эксперименты.','Logits, forward hooks, and controlled experiments.'])

study('05-superposition','Toy Models of Superposition',2022,'Elhage et al.',
'https://transformer-circuits.pub/2022/toy_model/index.html',
['Superposition: больше признаков, чем измерений','Superposition: more features than dimensions'],
['Обучить tied-weight bottleneck и сравнить геометрию features при плотных и разреженных данных.',
 'Train a tied-weight bottleneck and compare feature geometry under dense and sparse data.'],
['Feature не обязана совпадать с одним neuron. Несколько редко совместно активных признаков могут кодироваться перекрывающимися направлениями в пространстве меньшей размерности. Это создаёт interference, которую sparsity и нелинейное восстановление иногда позволяют уменьшить.\n\nСинтетические входные признаки известны, поэтому можно непосредственно изучить их геометрию. В настоящей LLM такие признаки заранее неизвестны: назвать neuron по нескольким примерам недостаточно.',
 'Features need not correspond one-to-one with neurons. Rarely co-active features can occupy overlapping directions in a lower-dimensional space, creating interference that sparsity and nonlinear reconstruction can sometimes reduce.\n\nKnown synthetic inputs expose feature geometry directly. Real LLM features are not given in advance; a neuron label based on a few examples is insufficient.'],
r'''
$$
h=xW^\top,\quad \hat x=\operatorname{ReLU}(hW+b),\quad
L=\mathbb E\frac1F\sum_i w_i(\hat x_i-x_i)^2,\qquad \operatorname{rank}(W)\le D<F.
$$
''',
['W имеет форму [D,F], его столбцы — направления входных features. При F>D невозможно сделать все ненулевые столбцы взаимно ортогональными. ReLU и bias могут подавлять некоторые interference terms, но не устраняют ограничение размерности.\n\nPresence probability меняет distribution данных. Сравнивать raw average loss плотного и редкого наборов напрямую неправильно: zero predictor уже получает меньший loss на редком наборе. Поэтому отдельно показываем zero baseline и оцениваем оба model на общем held-out distribution. Geometry и losses — наблюдения этого маленького эксперимента, не универсальный закон для каждого seed.',
 'W is [D,F]; columns represent feature directions. F>D prevents all nonzero columns from being orthogonal. ReLU/bias can suppress some interference without removing the dimensionality constraint.\n\nPresence probability changes the data distribution. Comparing raw dense/sparse average losses is misleading because a zero predictor already benefits from sparsity. Report zero baselines and evaluate both models on a common held-out distribution. Geometry/losses describe this small experiment, not a universal result for every seed.'],
[[('F, D','число признаков и bottleneck width','F=5, D=2'),('W, b','tied encoder/decoder и bias','[D,F], [F]'),('p, wᵢ','presence probability и importance','скаляр, [F]')],
 [('F, D','feature count and bottleneck width','F=5, D=2'),('W, b','tied encoder/decoder and bias','[D,F], [F]'),('p, wᵢ','presence probability and importance','scalar, [F]')]],
[step('Шаг 1. Фиксируем генераторы данных и одинаковую начальную модель.','Step 1. Fix data generators and identical model initialization.', '''
 features,width=5,2
 class Bottleneck(nn.Module):
     def __init__(self):
         super().__init__();self.W=nn.Parameter(torch.randn(width,features)*0.1);self.bias=nn.Parameter(torch.zeros(features))
     def forward(self,x):return F.relu(x@self.W.T@self.W+self.bias)
 def sample_features(count,p,generator):
     return torch.rand(count,features,generator=generator)*(torch.rand(count,features,generator=generator)<p)
 def fit(p):
     torch.manual_seed(7);network=Bottleneck();generator=torch.Generator().manual_seed(101)
     optimizer=torch.optim.Adam(network.parameters(),lr=0.025)
     for iteration in range(500):
         data=sample_features(256,p,generator);loss=(network(data)-data).square().mean()
         optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
     return network
 dense,sparse=fit(1.),fit(0.05)
 '''),step('Шаг 2. Показываем направления пяти features в двумерном bottleneck.','Step 2. Visualize five feature directions in a two-dimensional bottleneck.', '''
 fig,axes=plt.subplots(1,2,figsize=(8,3))
 for axis,network,title in zip(axes,[dense,sparse],['dense training','sparse training']):
     vectors=network.W.detach()
     for index in range(features):
         axis.arrow(0,0,float(vectors[0,index]),float(vectors[1,index]),head_width=0.03,length_includes_head=True)
         axis.text(float(vectors[0,index]),float(vectors[1,index]),str(index))
     axis.set_xlim(-1.5,1.5);axis.set_ylim(-1.5,1.5);axis.set_aspect('equal');axis.set_title(title)
     assert torch.linalg.matrix_rank(vectors)<=width
 plt.tight_layout();plt.show()
 '''),step('Шаг 3. Избегаем нечестного сравнения sparse/dense raw loss.','Step 3. Avoid misleading sparse/dense raw-loss comparisons.', '''
 shared=sample_features(2048,0.1,torch.Generator().manual_seed(222))
 with torch.no_grad():
     for name,network in [('dense',dense),('sparse',sparse)]:
         error=(network(shared)-shared).square().mean().item()
         print(name,'common-distribution MSE:',error)
         assert math.isfinite(error)
     print('zero baseline:',shared.square().mean().item())
 norms=sparse.W.detach().norm(dim=0)
 normalized=sparse.W.detach()/norms.clamp_min(1e-8)
 gram=normalized.T@normalized
 print('column norms:',norms.tolist(),'largest absolute off-diagonal:',(gram-torch.diag(gram.diag())).abs().max().item())
 ''')],
['1. Измените sparsity, сохранив compute budget и held-out distribution.\n2. Сделайте importance одного feature в 10 раз выше.\n3. Сравните несколько seed и число почти нулевых columns.',
 '1. Change sparsity with matched compute/held-out data.\n2. Increase one feature’s importance tenfold.\n3. Compare seeds and nearly zero columns.'],
['Меняется оптимальная trade-off между interference и игнорированием features. Один красивый pentagon не доказательство общего механизма. Near-zero columns могут означать dropped features; их нельзя молча нормировать и объявлять найденными concepts.',
 'The trade-off between interference and dropped features changes. One appealing pentagon is not general evidence. Near-zero columns may represent dropped features; do not silently normalize them into claimed concepts.'],
['Маленький tied-ReLU toy model с известными входными features; не реконструкция semantic features LLM.', 'Small tied-ReLU toy model with known input features; not LLM semantic-feature recovery.'],
'''
manual_vectors=torch.tensor([[1.,0.,1/math.sqrt(2)],[0.,1.,1/math.sqrt(2)]])
manual_gram=manual_vectors.T@manual_vectors
assert torch.linalg.matrix_rank(manual_vectors)==2
assert manual_gram[0,2]>0.7;print('three directions in 2D cannot all be orthogonal')
''', ['Linear algebra, rank и reconstruction loss.','Linear algebra, rank, and reconstruction loss.'])

study('06-sparse-autoencoders','Towards Monosemanticity: Decomposing Language Models With Dictionary Learning',2023,'Bricken et al.',
'https://transformer-circuits.pub/2023/monosemantic-features/index.html',
['Sparse autoencoders: features, sparsity и held-out проверки','Sparse autoencoders: features, sparsity, and held-out checks'],
['Обучить SAE на известных sparse mixtures, проверить reconstruction, dead features и held-out correlations.',
 'Train an SAE on known sparse mixtures; measure reconstruction, dead features, and held-out correlations.'],
['SAE пытается представить активации через более широкий разреженный dictionary. Но низкий reconstruction loss сам по себе не делает features интерпретируемыми. Нужны sparsity, стабильность, held-out activation examples и interventions.\n\nВ этом уроке ground-truth dictionary известен: можно измерить correlations с настоящими источниками. Даже здесь features могут дробиться, дублироваться или не восстановиться однозначно. В LLM correlation с несколькими словами тем более не доказывает monosemanticity.',
 'An SAE approximates activations using a wider sparse dictionary. Low reconstruction loss alone does not make features interpretable; examine sparsity, stability, held-out examples, and interventions.\n\nKnown ground-truth mixtures permit direct source correlations. Features can still split, duplicate, or fail to recover uniquely. In LLMs, correlations with a few words are even less sufficient for monosemanticity claims.'],
r'''
$$
z=\operatorname{ReLU}(W_eh+b_e),\quad \hat h=W_dz+b_d,\quad
L=\mathbb E\left[\frac1D\|h-\hat h\|_2^2+\lambda\|z\|_1\right],\quad \|W_{d,:,j}\|_2=1.
$$
''',
['Reconstruction MSE здесь усредняется по activation dimensions, L1 суммируется по latent features, затем оба члена усредняются по batch. Эта convention определяет смысл λ.\n\nБез ограничения decoder norms можно уменьшить z в c раз и увеличить decoder в c раз: reconstruction не изменится, L1 уменьшится. Поэтому нормируем columns decoder после optimizer step. Это простая constraint-процедура для урока, не воспроизведение всех деталей optimizer статьи.\n\nHeld-out correlation показывает association с известным synthetic source. Смотрите не только максимум correlation: несколько learned features могут совпасть с одним source, а другие sources потеряться. Dead features и reconstruction-versus-sparsity trade-off нужно показывать явно.',
 'Reconstruction MSE is averaged over activation dimensions; L1 is summed over latent features, then both are averaged over the batch. This convention determines λ.\n\nWithout decoder norm constraints, divide z by c and multiply the decoder by c: reconstruction stays fixed while L1 falls. We renormalize decoder columns after each step, a simple educational constraint rather than every optimizer detail from the paper.\n\nHeld-out correlations measure association with known synthetic sources. Maximal correlations can hide duplicates and missed sources. Report dead features and reconstruction/sparsity trade-offs explicitly.'],
[[('h, z','активации и SAE features','[B,D], [B,M]'),('Wd, We','decoder и encoder','[D,M], [M,D]'),('λ, M','sparsity weight и dictionary size','λ≥0, M>D')],
 [('h, z','activations and SAE features','[B,D], [B,M]'),('Wd, We','decoder and encoder','[D,M], [M,D]'),('λ, M','sparsity weight and dictionary size','λ≥0, M>D')]],
[step('Шаг 1. Генерируем independent train/test sparse mixtures.','Step 1. Generate independent training/test sparse mixtures.', '''
 D,true_count,learned_count=4,8,12
 dictionary=F.normalize(torch.randn(true_count,D),dim=1)
 def mixture(count,seed):
     generator=torch.Generator().manual_seed(seed)
     source=(torch.rand(count,true_count,generator=generator)<0.06).float()*(0.5+torch.rand(count,true_count,generator=generator))
     return source@dictionary,source
 train,train_source=mixture(2048,12);test,test_source=mixture(1024,13)
 class SAE(nn.Module):
     def __init__(self):
         super().__init__();self.encoder=nn.Linear(D,learned_count);self.decoder=nn.Linear(learned_count,D)
         nn.init.constant_(self.encoder.bias,-0.05)
         self.constrain()
     def constrain(self):
         with torch.no_grad():self.decoder.weight.div_(self.decoder.weight.norm(dim=0,keepdim=True).clamp_min(1e-8))
     def forward(self,h):
         z=F.relu(self.encoder(h));return self.decoder(z),z
 '''),step('Шаг 2. Учим SAE и измеряем held-out reconstruction и feature usage.','Step 2. Fit the SAE and measure held-out reconstruction and usage.', '''
 sae=SAE();optimizer=torch.optim.Adam(sae.parameters(),lr=0.01);penalty=0.025
 generator=torch.Generator().manual_seed(14)
 for iteration in range(700):
     batch=train[torch.randint(len(train),(128,),generator=generator)]
     reconstructed,z=sae(batch)
     loss=(reconstructed-batch).square().mean()+penalty*z.abs().sum(-1).mean()
     optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step();sae.constrain()
 with torch.no_grad():
     reconstructed,z=sae(test)
     mse=(reconstructed-test).square().mean().item();baseline=test.square().mean().item()
     usage=(z>1e-4).float().mean(0)
 assert mse<baseline and torch.allclose(sae.decoder.weight.norm(dim=0),torch.ones(learned_count),atol=1e-5)
 print('held-out MSE / zero baseline:',mse,baseline,'mean active features:',(z>1e-4).float().sum(-1).mean().item())
 print('dead features:',(usage==0).sum().item())
 '''),step('Шаг 3. Сравниваем learned features с известными источниками, не назначая имена по train examples.','Step 3. Compare features with known sources instead of naming them from training examples.', '''
 centered_z=z-z.mean(0);centered_source=test_source-test_source.mean(0)
 correlations=centered_z.T@centered_source/(centered_z.norm(dim=0)[:,None]*centered_source.norm(dim=0)[None,:]).clamp_min(1e-8)
 assert torch.isfinite(correlations).all()
 plt.imshow(correlations,vmin=-1,vmax=1,cmap='coolwarm',aspect='auto');plt.xlabel('known source feature');plt.ylabel('SAE feature');plt.colorbar();plt.show()
 print('best absolute correlation per source:',correlations.abs().max(0).values.tolist())
 print('Correlations alone do not prove a causal or unique feature decomposition.')
 ''')],
['1. Сравните λ=0 и λ=0.1 с теми же данными.\n2. Уберите normalization decoder и проверьте scaling loophole.\n3. Повторите обучение с другим seed и сопоставьте dictionaries, а не номера features.',
 '1. Compare λ=0 and λ=0.1 on identical data.\n2. Remove decoder normalization and inspect the scaling loophole.\n3. Repeat with another seed and match dictionaries rather than feature indices.'],
['Features могут переставляться и дробиться; index не является identity. Низкая MSE без sparsity может быть просто обычным autoencoder. Для реального model analysis отдельно измеряют preservation downstream behavior и эффект feature interventions.',
 'Features may permute/split; index is not identity. Low MSE without sparsity may simply describe an ordinary autoencoder. Real model analysis also measures downstream-behavior preservation and feature-intervention effects.'],
['SAE на synthetic activations с известными источниками. Нет language-model checkpoint, monosemantic naming или reproduction Claude features.', 'SAE on synthetic activations with known sources; no LM checkpoint, monosemantic naming, or Claude-feature reproduction.'],
'''
manual_z=torch.tensor([[1.,0.]]);manual_D=torch.eye(2)
assert torch.equal(manual_z@manual_D.T,(manual_z/2)@(manual_D*2).T)
assert (manual_z/2).abs().sum()<manual_z.abs().sum()
print('Unconstrained decoder scaling can reduce L1 without improving reconstruction.')
''', ['Superposition, ReLU, autoencoders и train/test split.','Superposition, ReLU, autoencoders, and train/test splits.'])

study('07-attribution-validation','Circuit Tracing: Revealing Computational Graphs in Language Models',2025,'Ameisen et al.',
'https://transformer-circuits.pub/2025/attribution-graphs/methods.html',
['Attribution graphs: локальный gradient и настоящая intervention','Attribution graphs: local gradients versus interventions'],
['Проверить first-order attribution на нелинейном counterexample, сравнить с exact patching и path-integrated gradients.',
 'Test first-order attribution on a nonlinear counterexample and compare exact interventions with path-integrated gradients.'],
['Attribution graph — гипотеза о вычислении, требующая проверки. Circuit Tracing использует обученную replacement model с cross-layer transcoders и отдельные validation процедуры. Здесь разбираем только одну из базовых опасностей локального attribution: gradient около одной точки может не предсказать большую intervention.\n\nДополнительная работа: [Axiomatic Attribution for Deep Networks — Sundararajan et al., 2017](https://arxiv.org/abs/1703.01365). Integrated gradients интегрирует чувствительность вдоль выбранного пути; путь и baseline остаются частью определения, а не объективным ответом «какая feature всё объясняет».',
 'An attribution graph is a computation hypothesis requiring validation. Circuit Tracing uses a trained replacement model with cross-layer transcoders and dedicated validation procedures. We isolate one basic risk: a local gradient may fail to predict a large intervention.\n\nRelated work: [Axiomatic Attribution for Deep Networks — Sundararajan et al., 2017](https://arxiv.org/abs/1703.01365). Integrated gradients integrates sensitivity along a chosen path; path/baseline choices remain part of its definition, not a uniquely objective explanation.'],
r'''
$$
\Delta f=f(h_c)-f(h_b),\quad \widehat{\Delta f}_{local}=\nabla f(h_b)^\top(h_c-h_b).
$$
$$
IG_i=(h_{c,i}-h_{b,i})\int_0^1\frac{\partial f(h_b+\alpha(h_c-h_b))}{\partial h_i}\,d\alpha,\quad \sum_i IG_i=\Delta f.
$$
''',
['Локальная формула — первый член Taylor approximation. При большом сдвиге через nonlinear threshold пропущенные члены могут быть существенными. Нулевой gradient в baseline не означает, что feature не влияет на другие точки.\n\nДля гладкой функции вдоль пути сумма IG равна полной разнице по fundamental theorem of calculus; для piecewise-smooth ReLU функций это выполняется при обычных условиях вдоль пути. Численное интегрирование даёт approximation, которую нужно сравнить с exact difference.\n\nДаже completeness IG не доказывает уникальность circuit. Redundant paths могут скрывать эффект single-site ablation, а replacement model может менять поведение оригинала. Нужно измерять fidelity и проверять гипотезы настоящими interventions.',
 'Local attribution is a first-order Taylor approximation. Large shifts crossing nonlinear thresholds can make omitted terms substantial. A zero baseline gradient does not imply global irrelevance.\n\nAlong a sufficiently regular path, IG completeness follows from the fundamental theorem of calculus; usual piecewise-smooth ReLU paths satisfy the corresponding conditions. Numerical integration must be checked against exact differences.\n\nIG completeness still does not establish a unique circuit. Redundant paths can hide single-site effects, and replacement models may alter original behavior. Measure fidelity and validate hypotheses with interventions.'],
[[('hb, hc','baseline/corrupt и clean states','[D]'),('∇f, Δh','local gradient и intervention','[D], [D]'),('IG','attribution выбранного пути','[D]')],
 [('hb, hc','baseline/corrupt and clean states','[D]'),('∇f, Δh','local gradient and intervention','[D], [D]'),('IG','chosen-path attribution','[D]')]],
[step('Шаг 1. Строим нелинейный пример, где gradient пропускает причинный эффект.','Step 1. Construct a nonlinear example where a gradient misses an intervention effect.', '''
 def score(h):return F.relu(h[...,0]-1).square()+0.5*h[...,1]
 baseline=torch.tensor([0.,1.]);clean=torch.tensor([2.,3.]);delta=clean-baseline
 point=baseline.clone().requires_grad_();gradient=torch.autograd.grad(score(point),point)[0]
 local=gradient*delta;exact=score(clean)-score(baseline)
 first_only=baseline.clone();first_only[0]=clean[0]
 assert gradient[0]==0 and score(first_only)-score(baseline)==1
 print('local attribution:',local.tolist(),'sum:',local.sum().item(),'exact difference:',exact.item())
 '''),step('Шаг 2. Численно интегрируем gradients по пути и проверяем completeness.','Step 2. Integrate gradients numerically and check completeness.', '''
 alpha=torch.linspace(0,1,401)
 points=(baseline[None,:]+alpha[:,None]*delta).requires_grad_()
 gradients=torch.autograd.grad(score(points).sum(),points)[0]
 integrated=delta*torch.trapezoid(gradients,alpha,dim=0)
 assert torch.allclose(integrated.sum(),exact,atol=1e-4)
 plt.bar([0,1],local.tolist(),width=0.35,label='local',color='gray')
 plt.bar([0.35,1.35],integrated.tolist(),width=0.35,label='path integrated',color='#d73535')
 plt.xticks([0.175,1.175],['nonlinear feature','linear feature']);plt.ylabel('attribution');plt.legend();plt.show()
 '''),step('Шаг 3. Single-site ablation может пропустить redundant mechanism.','Step 3. Single-site ablation can miss a redundant mechanism.', '''
 def redundant(h):return torch.maximum(h[0],h[1])
 original=torch.tensor([2.,2.]);single=original.clone();single[0]=0
 joint=torch.zeros(2)
 assert redundant(single)==redundant(original) and redundant(joint)<redundant(original)
 print('single ablation effect: 0; joint ablation effect:',(redundant(original)-redundant(joint)).item())
 print('No single-site effect does not imply no circuit involvement.')
 ''')],
['1. Делайте intervention всё меньше и сравните local/exact difference.\n2. Смените baseline и пересчитайте IG.\n3. Что нужно проверить, прежде чем переносить граф replacement model на original model?',
 '1. Shrink interventions and compare local/exact effects.\n2. Change the IG baseline.\n3. What must be checked before transferring a replacement-model graph to the original?'],
['Taylor approximation лучше локально при подходящей гладкости. IG зависит от baseline/path. Нужны held-out fidelity, preservation нужного поведения, matched interventions и учёт пропущенных путей; красивые edges сами этого не гарантируют.',
 'Taylor approximations improve locally under suitable smoothness. IG depends on baseline/path. Check held-out fidelity, behavior preservation, matched interventions, and missing paths; visually appealing edges do not establish these.'],
['Local attribution, IG и intervention controls на известной функции. Не реализация cross-layer transcoder или полного Circuit Tracing pipeline.', 'Local attribution, IG, and intervention controls on a known function; not cross-layer transcoders or the full Circuit Tracing pipeline.'],
'''
manual_h=torch.tensor(0.,requires_grad=True)
manual_f=F.relu(manual_h-1).square();manual_f.backward()
assert manual_h.grad==0 and F.relu(torch.tensor(2.)-1).square()==1
print('Zero local gradient can coexist with a nonzero finite intervention effect.')
''', ['Activation patching, gradients и численное интегрирование.','Activation patching, gradients, and numerical integration.'])


INTERPRETATIONS = {
 '01-residual-circuits': ['Совпадение QK/OV lookup и forward проверяет ориентацию матриц. Вклады logits складываются при фиксированном readout, но не являются автоматически total ablation effects. Ошибка naive LN decomposition ожидаема и служит negative control.', 'Matching QK/OV lookup and forward checks matrix orientation. Fixed-readout contributions add but are not automatically total ablation effects. Naive LN decomposition should fail, serving as a negative control.'],
 '02-induction': ['Высокий weight на позиции B подтверждает работу вручную заданного induction circuit. Ablation и permutation control отделяют алгоритм от простого копирования A и от имён токенов. Это не наблюдение emergence во время обучения.', 'High attention at B verifies the hand-designed induction circuit. Ablation and permutation controls distinguish it from copying A and memorizing token names. This does not observe training-time emergence.'],
 '03-tuned-lens': ['Held-out KL измеряет совпадение distribution с teacher, argmax agreement — только выбранный класс. Их улучшение не означает, что translator стал частью причинного механизма teacher.', 'Held-out KL measures distribution agreement; argmax agreement measures only the chosen class. Improvement does not make the translator a causal component of the teacher.'],
 '04-activation-patching': ['Signal patch восстанавливает metric, context patch почти не влияет, wrong-cache сохраняет corrupt result. Эти controls проверяют метод на известной задаче. Zero ablation использует другую, не встречавшуюся на train baseline.', 'Signal patches recover the metric, context patches have little effect, and wrong-cache patches preserve the corrupt result. These validate the method on known ground truth. Zero ablation uses a different baseline outside training support.'],
 '05-superposition': ['Смотрите на norms и overlaps вместе с loss на общем distribution. Низкий sparse loss без baseline легко переоценить. Разные seeds могут дать повороты, перестановки и dropped features.', 'Read norms/overlaps together with common-distribution loss. Sparse losses are easy to overstate without a baseline. Different seeds can rotate/permutate representations or drop features.'],
 '06-sparse-autoencoders': ['Reconstruction ниже zero baseline подтверждает полезное восстановление. Usage и correlations показывают дополнительные свойства, но ни одно число не доказывает semantic monosemanticity или uniqueness dictionary.', 'Reconstruction below the zero baseline establishes useful reconstruction. Usage and correlations add diagnostics, but no single number proves semantic monosemanticity or dictionary uniqueness.'],
 '07-attribution-validation': ['Local attribution пропускает threshold effect, интеграл восстанавливает полную разницу выбранного пути. Redundancy показывает, почему отсутствие single-site effect не доказывает отсутствие механизма.', 'Local attribution misses the threshold effect; integration recovers the full difference along the chosen path. Redundancy shows why no single-site effect does not establish mechanism absence.'],
}
for item in STUDIES:
    item['interpretation'] = INTERPRETATIONS[item['slug']]


def build():
    build_studies(STUDIES, ROOT, track='interpretability')


if __name__=='__main__':
    build()
