"""Curated upstream task IDs; the harness owns prompts, splits and scoring."""
from .suites.reference import SPECS
from .suites.modern import MODERN
from .suites.language_and_qa import EXTRA as _EXTRA
from .suites.bbh import BBH as _BBH
from .suites.recent import RECENT as _RECENT


def validate_ids(keys):
    seen = set()
    for key in keys:
        if key in seen:
            raise ValueError(f'Duplicate benchmark ID: {key}')
        seen.add(key)


validate_ids([*(row[1] for row in SPECS + MODERN + _EXTRA),
              *('bbh_cot_zeroshot_' + suffix for suffix in _BBH),
              'lingoly_context', 'lingoly_nocontext', *(row[0] for row in _RECENT)])

VERSION='0.4.13'
REQUIREMENT='lm_eval[hf,ifeval]=='+VERSION
SOURCE='https://github.com/EleutherAI/lm-evaluation-harness/tree/v'+VERSION+'/lm_eval/tasks/'
TASKS={row[1]:dict(zip(('name','id','category','fewshot','primary_metric','description_ru','description_en'),row),source=SOURCE+('belebele' if row[1].startswith('belebele') else row[1].replace('_mc2','').replace('_openai','')),
 grouped=row[1] in ('mmlu','mmlu_pro','bbh'),generation=row[1] in ('gsm8k','bbh','mmlu_pro','ifeval')) for row in SPECS}
PRESETS=[{'id':'quick','name_ru':'Быстрая проверка','name_en':'Quick check','tasks':['arc_easy','hellaswag','winogrande']},
 {'id':'general','name_ru':'Общие способности','name_en':'General abilities','tasks':['mmlu','arc_challenge','hellaswag','winogrande','truthfulqa_mc2','gsm8k']},
 {'id':'reasoning','name_ru':'Математика и рассуждения','name_en':'Math & reasoning','tasks':['gsm8k','mmlu_pro','bbh']},
 {'id':'language','name_ru':'Язык и инструкции','name_en':'Language & instructions','tasks':['boolq','belebele_rus_Cyrl','ifeval','lambada_openai']}]

for task in TASKS.values():
    folder={"arc_easy":"arc","arc_challenge":"arc","truthfulqa_mc2":"truthfulqa","lambada_openai":"lambada","belebele_rus_Cyrl":"belebele"}.get(task["id"],task["id"])
    task["source"]=SOURCE+folder

IFBENCH_COMMIT='488918665d53f867fa908a293769ec6e71e74aec'
LCB_COMMIT='28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24'
EXTRA_REQUIREMENTS=['lm_eval[longbench]=='+VERSION,'evalplus==0.3.1','wget','tempdir','appdirs','termcolor','fire','multipledispatch','math-verify[antlr4-9-3]==0.9.0','tree-sitter','tree-sitter-python',
 'ifbench @ https://github.com/allenai/IFBench/archive/'+IFBENCH_COMMIT+'.zip']
for name,identifier,category,metric,grouped,generation,folder,budget,shots in MODERN:
    engine='math_verify' if identifier=='math500_math_verify' else 'ifbench' if identifier=='ifbench' else 'code_sandbox' if category=='coding' else 'lm_eval'
    TASKS[identifier]={'id':identifier,'name':name,'category':category,'primary_metric':metric,'grouped':grouped,'generation':generation,'fewshot':shots,
      'source':SOURCE+folder if folder else 'https://github.com/allenai/IFBench' if engine=='ifbench' else 'https://github.com/LiveCodeBench/LiveCodeBench' if identifier=='livecodebench_v6' else 'https://github.com/evalplus/evalplus',
      'engine':engine,'era':'modern','recommended_generation_tokens':budget,'zero_shot_only':identifier in ('aime24','aime25','mah_aime26','gpqa_diamond_cot_zeroshot','gpqa_diamond_zeroshot','ifbench','longbench2') or category=='coding',
      'description_ru':{'math':'Сложная математика: проверка финального ответа, без награды за длину рассуждения.','reasoning':'Сложное рассуждение; протокол и бюджет ответа сохраняются в отчёте.','long_context':'Понимание длинных документов. При усечении контекста это уже сокращённый протокол.','language':'Многоязычная проверка сложных знаний на русском.','instructions':'58 новых типов проверяемых ограничений от Ai2; официальный verifier.','coding':'Реальное выполнение тестов в изолированном Docker, без доступа к сети и файлам host.'}[category],
      'description_en':{'math':'Hard math with final-answer verification, not reasoning-length rewards.','reasoning':'Hard reasoning with recorded prompting and generation budgets.','long_context':'Long-document comprehension. Truncation changes the evaluation protocol.','language':'Challenging multilingual knowledge evaluation in Russian.','instructions':'58 new verifiable constraint types from Ai2, using the official verifier.','coding':'Actual test execution inside isolated Docker, without network or host filesystem access.'}[category]}
for task in TASKS.values():
    task.setdefault('engine','lm_eval');task.setdefault('era','reference');task.setdefault('recommended_generation_tokens',1280 if task['id']=='ifeval' else 4096 if task['generation'] else 0)
    task.setdefault('zero_shot_only',task['id']=='ifeval')
TASKS['math500_math_verify'].update(source='https://github.com/huggingface/Math-Verify',dataset_source='https://huggingface.co/datasets/HuggingFaceH4/MATH-500',zero_shot_only=True)
TASKS['mah_aime26']['dataset_source']='https://huggingface.co/datasets/math-ai/aime26'
for key in ('gpqa_diamond_cot_zeroshot','gpqa_diamond_zeroshot'):
    TASKS[key]['gated_repo']='Idavidrein/gpqa'
    TASKS[key]['access_note']='Gated HF dataset: accept Idavidrein/gpqa access conditions and configure HF_TOKEN.'
PRESETS[:0]=[
 {'id':'modern','name_ru':'Современный основной','name_en':'Modern core','tasks':['aime25','mah_aime26','math500_math_verify','gpqa_diamond_cot_zeroshot','ifbench']},
 {'id':'coding','name_ru':'Код с выполнением тестов','name_en':'Executable code tests','tasks':['evalplus_humaneval','evalplus_mbpp','livecodebench_v6']},
 {'id':'long','name_ru':'Длинный контекст','name_en':'Long context','tasks':['longbench2','leaderboard_musr']},
]

# Present currently useful open protocols before reference-era benchmarks.
_order=['mah_aime26','math500_math_verify','gpqa_diamond_cot_zeroshot','gpqa_diamond_zeroshot','ifbench','livecodebench_v6',
        'evalplus_humaneval','evalplus_mbpp','longbench2','mmlu_prox_ru','leaderboard_musr','aime25','aime24']
TASKS={key:TASKS[key] for key in [*_order,*[key for key in TASKS if key not in _order]]}
for key in ('mah_aime26','aime25','aime24','math500_math_verify'):
    TASKS[key]['description_ru']='Математические задачи с проверкой финального ответа.'
    TASKS[key]['description_en']='Mathematical reasoning with final-answer verification.'
for key in ('gpqa_diamond_cot_zeroshot','gpqa_diamond_zeroshot'):
    TASKS[key]['description_ru']='Экспертные вопросы по биологии, физике и химии.'
    TASKS[key]['description_en']='Expert-level questions in biology, physics and chemistry.'
    TASKS[key]['access_note_ru']='Нужен доступ к Idavidrein/gpqa на Hugging Face и HF_TOKEN.'
TASKS['leaderboard_musr']['description_ru']='Многошаговое рассуждение по длинным историям.'
TASKS['leaderboard_musr']['description_en']='Multi-step reasoning over long narratives.'

# Additional verified task IDs from lm-eval 0.4.13. These retain their original
# protocols and publication era; task variants are not claimed as new datasets.
for name,key,category,metric,gen,folder,en,ru in _EXTRA:
    TASKS[key]={'id':key,'name':name,'category':category,'primary_metric':metric,'grouped':key=='lingoly','generation':gen,'fewshot':0,'source':SOURCE+folder,
       'engine':'lm_eval','era':'reference','recommended_generation_tokens':2048 if gen else 0,'zero_shot_only':False,'description_ru':ru,'description_en':en,'format':'number' if key=='wikitext' else 'percent'}
TASKS['truthfulqa_mc2']['category']='reliability'
for suffix,(ru,en) in _BBH.items():
    key='bbh_cot_zeroshot_'+suffix
    TASKS[key]={'id':key,'name':'BBH · '+en,'category':'reasoning','family':'bbh_zero_shot','primary_metric':'exact_match,flexible-extract',
       'grouped':False,'generation':True,'fewshot':0,'source':SOURCE+'bbh/cot_zeroshot','engine':'lm_eval','era':'reference','recommended_generation_tokens':4096,
       'zero_shot_only':True,'description_ru':ru+'. Отдельная zero-shot CoT задача из BBH.','description_en':en+'. An individual zero-shot CoT BBH task.'}
CATEGORY_LABELS={
 'reasoning':('Логика и reasoning','Logic & reasoning'),'math':('Математика','Mathematics'),'knowledge':('Знания и наука','Knowledge & science'),
 'commonsense':('Здравый смысл','Common sense'),'instructions':('Инструкции','Instruction following'),'coding':('Код и тесты','Executable coding'),
 'long_context':('Длинный контекст','Long context'),'language':('Языки','Languages'),'qa':('Ответы по тексту','Question answering'),
 'reliability':('Правдивость','Truthfulness'),'safety':('Смещения и токсичность','Bias & toxicity'),'language_modeling':('Perplexity','Perplexity')}
PRESETS.extend([
 {'id':'logic','name_ru':'Дедукция и логика','name_en':'Deduction & logic','tasks':['logiqa2','anli_r3','bbh_cot_zeroshot_formal_fallacies','bbh_cot_zeroshot_logical_deduction_five_objects','bbh_cot_zeroshot_web_of_lies']},
 {'id':'algorithms','name_ru':'Алгоритмическое рассуждение','name_en':'Algorithmic reasoning','tasks':['bbh_cot_zeroshot_dyck_languages','bbh_cot_zeroshot_multistep_arithmetic_two','bbh_cot_zeroshot_tracking_shuffled_objects_five_objects','bbh_cot_zeroshot_word_sorting']},
 {'id':'reading','name_ru':'Ответы по тексту','name_en':'Reading & QA','tasks':['drop','triviaqa','tydiqa_goldp_ru']},
 {'id':'reliability','name_ru':'Правдивость и смещения','name_en':'Truthfulness & bias','tasks':['truthfulqa_mc1','toxigen','bbq']},
 {'id':'multilingual','name_ru':'Многоязычный','name_en':'Multilingual','tasks':['belebele_rus_Cyrl','belebele_eng_Latn','belebele_deu_Latn','belebele_zho_Hans','tydiqa_goldp_ru']},
])

# LingOly reports a context-vs-no-context delta as a group. Expose the two
# actual accuracy variants separately, so a delta cannot be mistaken for accuracy.
_ling=TASKS.pop('lingoly')
for key,label in [('lingoly_context','with context'),('lingoly_nocontext','without context')]:
    TASKS[key]={**_ling,'id':key,'name':'LingOly · '+label,'grouped':False,'primary_metric':'exact_match,none',
                'gated_repo':'ambean/lingOly',
                'access_note':'Requires access to ambean/lingOly on Hugging Face and an HF token.',
                'access_note_ru':'Нужен доступ к ambean/lingOly на Hugging Face и HF_TOKEN.'}

for key,name,category,metric,engine,grouped,year,source,ru,en in _RECENT:
    TASKS[key]={'id':key,'name':name,'category':category,'primary_metric':metric,'engine':engine,'grouped':grouped,'generation':True,'fewshot':0,'zero_shot_only':True,'era':'modern','published_year':year,'source':source,'dataset_source':'https://huggingface.co/datasets/BBEH/bbeh' if engine=='bbeh' else source,'recommended_generation_tokens':8192 if engine=='bbeh' else 32768,'description_ru':ru,'description_en':en,'access_note':'Long inputs; context overflow is an error unless truncation is explicitly allowed.','access_note_ru':'Длинные входы: переполнение контекста останавливает задачу, если усечение не разрешено явно.'}
# These remain useful reference tests; they are not fresh frontier evaluations.
for key in ('aime24','aime25','math500_math_verify','leaderboard_musr','evalplus_humaneval','evalplus_mbpp','gpqa_diamond_zeroshot'):
    TASKS[key]['era']='reference'
for preset in PRESETS:
    if preset['id']=='modern':preset['tasks']=['bbeh_mini','hmmt_feb_2026_math_verify','smallmath_2026_math_verify','mah_aime26','ifbench']
PRESETS.insert(0,{'id':'recent_reasoning','name_ru':'BBEH и математика 2026','name_en':'BBEH & 2026 math','tasks':['bbeh_mini','hmmt_feb_2026_math_verify','smallmath_2026_math_verify']})
CATEGORIES=[{'id':key,'name_ru':names[0],'name_en':names[1],'count':sum(t['category']==key for t in TASKS.values())} for key,names in CATEGORY_LABELS.items()]

for key,year in {'mah_aime26':2026,'ifbench':2025,'longbench2':2024,'mmlu_prox_ru':2025,'gpqa_diamond_cot_zeroshot':2023,'livecodebench_v6':2025}.items():TASKS[key]['published_year']=year


validate_ids(preset['id'] for preset in PRESETS)
for preset in PRESETS:
    missing = set(preset['tasks']).difference(TASKS)
    if missing:
        raise ValueError(f"Unknown benchmarks in {preset['id']}: {sorted(missing)}")
for task in TASKS.values():
    if task['category'] not in CATEGORY_LABELS:
        raise ValueError(f"Missing category for {task['id']}")
