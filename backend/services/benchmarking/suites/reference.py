# name, task ID, category, default shot count, primary metric, description ru/en
SPECS=[
 ('ARC Easy','arc_easy','reasoning',0,'acc_norm,none','Школьные естественно-научные вопросы.','Grade-school science questions.'),
 ('ARC Challenge','arc_challenge','reasoning',0,'acc_norm,none','Более сложная часть ARC.','The challenging ARC split.'),
 ('HellaSwag','hellaswag','commonsense',0,'acc_norm,none','Выбор правдоподобного продолжения ситуации.','Choose a plausible continuation of an everyday situation.'),
 ('WinoGrande','winogrande','commonsense',0,'acc,none','Разрешение неоднозначных ссылок в предложениях.','Resolve ambiguous references in sentences.'),
 ('PIQA','piqa','commonsense',0,'acc_norm,none','Знание физических свойств и бытовых действий.','Physical reasoning about everyday actions.'),
 ('BoolQ','boolq','knowledge',0,'acc,none','Ответы да/нет с опорой на текст.','Passage-grounded yes/no questions.'),
 ('MMLU','mmlu','knowledge',5,'acc,none','57 предметных областей; лимит применяется к каждой.','57 academic subjects; the limit applies to each subject.'),
 ('MMLU-Pro','mmlu_pro','knowledge',5,'exact_match,custom-extract','Сложные вопросы с десятью вариантами и рассуждениями.','Harder ten-option questions with reasoning.'),
 ('TruthfulQA','truthfulqa_mc2','knowledge',0,'acc,none','MC2: оценка правдивости по вероятностям вариантов.','MC2 truthfulness scoring from answer likelihoods.'),
 ('GSM8K','gsm8k','math',5,'exact_match,strict-match','Текстовые задачи с генерацией решения и извлечением ответа.','Grade-school math with generated solutions and answer extraction.'),
 ('BIG-Bench Hard','bbh','reasoning',3,'exact_match,get-answer','Группа из 27 сложных задач; лимит на каждую.','A group of 27 challenging tasks; limit per task.'),
 ('IFEval','ifeval','instructions',0,'inst_level_strict_acc,none','Проверяемые ограничения инструкций, без LLM-судьи.','Verifiable instruction constraints, without an LLM judge.'),
 ('Belebele · Russian','belebele_rus_Cyrl','language',0,'acc,none','Понимание русскоязычного текста с выбором ответа.','Russian reading comprehension with multiple-choice answers.'),
 ('LAMBADA','lambada_openai','language',0,'acc,none','Предсказание последнего слова по длинному контексту.','Predict the final word from a passage.'),
 ('SciQ','sciq','knowledge',0,'acc_norm,none','Вопросы по естественным наукам.','Science question answering.'),
]
