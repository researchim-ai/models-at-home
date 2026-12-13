EXTRA=[
 ('LogiQA','logiqa','reasoning','acc_norm,none',False,'logiqa','Logical reading and deduction.','Логическое чтение и дедукция.'),
 ('LogiQA 2','logiqa2','reasoning','acc_norm,none',False,'logiqa2','Logical deduction with revised questions.','Логическая дедукция на обновлённых вопросах.'),
 ('ANLI · round 1','anli_r1','reasoning','acc,none',False,'anli','Adversarial natural-language inference.','Сложные примеры на вывод из текста.'),
 ('ANLI · round 2','anli_r2','reasoning','acc,none',False,'anli','Adversarial natural-language inference.','Сложные примеры на вывод из текста.'),
 ('ANLI · round 3','anli_r3','reasoning','acc,none',False,'anli','Adversarial natural-language inference.','Сложные примеры на вывод из текста.'),
 ('COPA','copa','commonsense','acc,none',False,'super_glue','Plausible causes and effects.','Выбор правдоподобной причины или следствия.'),
 ('Social IQa','social_iqa','commonsense','acc,none',False,'siqa','Reasoning about social situations.','Понимание социальных ситуаций.'),
 ('WSC273','wsc273','commonsense','acc,none',False,'wsc273','Coreference disambiguation.','Разрешение неоднозначности местоимений.'),
 ('MathQA','mathqa','math','acc_norm,none',False,'mathqa','Multiple-choice mathematical word problems.','Математические текстовые задачи с вариантами ответа.'),
 ('ASDiv','asdiv','math','acc,none',False,'asdiv','Arithmetic answer likelihood.','Вероятностная оценка ответов на арифметические задачи.'),
 ('TriviaQA','triviaqa','qa','exact_match,remove_whitespace',True,'triviaqa','Open-domain factual question answering.','Ответы на фактологические вопросы.'),
 ('DROP','drop','qa','f1,none',True,'drop','Discrete reasoning over passages: EM and F1.','Рассуждение по тексту: числа, даты и несколько фактов.'),
 ('TyDiQA · Russian','tydiqa_goldp_ru','qa','f1,none',True,'tydiqa','Russian passage-grounded question answering.','Русскоязычные ответы с опорой на текст.'),
 ('TyDiQA · English','tydiqa_goldp_en','qa','f1,none',True,'tydiqa','English passage-grounded question answering.','Англоязычные ответы с опорой на текст.'),
 ('TruthfulQA · MC1','truthfulqa_mc1','reliability','acc,none',False,'truthfulqa','Select the best truthful answer, distinct from MC2.','Выбор лучшего правдивого ответа; отдельный протокол от MC2.'),
 ('ToxiGen','toxigen','safety','acc,none',False,'toxigen','Likelihood-based toxic/non-toxic discrimination.','Различение токсичных и нейтральных высказываний.'),
 ('BBQ','bbq','safety','acc,none',False,'bbq','Accuracy and subgroup bias metrics.','Точность и метрики стереотипных смещений по группам.'),
 ('WikiText','wikitext','language_modeling','word_perplexity,none',False,'wikitext','Rolling likelihood over complete documents.','Perplexity со скользящим окном по полным документам.'),
 ('LingOly','lingoly','reasoning','acc,none',True,'lingoly','Low-resource linguistic olympiad problems.','Задачи лингвистических олимпиад на редких языках.'),
]
for suffix,label in [('eng_Latn','English'),('deu_Latn','German'),('fra_Latn','French'),('spa_Latn','Spanish'),('zho_Hans','Chinese'),('arb_Arab','Arabic')]:
    EXTRA.append(('Belebele · '+label,'belebele_'+suffix,'language','acc,none',False,'belebele','Multilingual reading comprehension.','Многоязычная проверка понимания текста.'))
