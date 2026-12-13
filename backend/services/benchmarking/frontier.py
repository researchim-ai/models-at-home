"""Pinned modern public tasks and a dated, explicit map of external frontier evaluations."""
BBEH_COMMIT='80d12ca916b7158f22293fcf3144f4d3d854d4be'
BBEH_REVISION='08e07a803851822c04399782ece3c4a07ce419f9'
MATH_DATA={
 'hmmt_feb_2026_math_verify':('MathArena/hmmt_feb_2026','589a53fe152febc0f4f99f3e561007bf8da8e664'),
 'smallmath_2026_math_verify':('MathArena/smallmath','13ef9727659718de8bcba221cfe8f8a65bf88a99'),
 'apex_2025_math_verify':('MathArena/apex_2025','ac8a641db12cc87be39e61ea89f2e04c80c5f2e7'),
}
# These entries are research/reference information, never runnable task IDs.
LANDSCAPE=[
 {'name':'Terminal-Bench 4.1','kind':'agent','source':'https://www.tbench.ai/','detail_ru':'Текущий основной релиз на официальном leaderboard. Нужны агент, terminal tools, Harbor и контейнеры; текстовый ответ не является результатом.','detail_en':'Current official leaderboard release. Requires an agent, terminal tools, Harbor and containers; a text answer is not a score.'},
 {'name':'SWE-bench Pro · Public','kind':'agent','source':'https://github.com/scaleapi/SWE-bench_Pro-os','detail_ru':'Решение задач в настоящих репозиториях. Нужны agent scaffold, checkout, patch и execution harness; single-turn LLM runner не подключён.','detail_en':'Real repository issues. Requires agent scaffold, checkout, patches and an execution harness; not connected to this single-turn runner.'},
 {'name':'ARC-AGI-3','kind':'agent','source':'https://arcprize.org/arc-agi/3','detail_ru':'Интерактивные игры, обучение на опыте и эффективность действий. Нужен официальный SDK и agent loop; это не ARC школьных вопросов.','detail_en':'Interactive games, learning from experience and action efficiency. Needs the official SDK and an agent loop; unrelated to grade-school ARC questions.'},
 {'name':'τ-bench 2.0 · multilingual / voice','kind':'agent','source':'https://github.com/sierra-research/tau2-bench/releases/tag/v2.0.0','detail_ru':'Релиз октября 2026: диалог, инструменты и user simulator. Результаты несовместимы с 1.x; нужен отдельный агентский evaluator.','detail_en':'October 2026 release: conversations, tools and a user simulator. Not comparable with 1.x; requires a dedicated agent evaluator.'},
 {'name':'LiveBench 2.0','kind':'release','source':'https://livebench.ai/','detail_ru':'Актуальный сайт публикует 2.0. Открытый HF reasoning snapshot содержит вопросы до ноября 2024; подменять им текущий релиз нельзя. Нужны данные и harness конкретного релиза.','detail_en':'The current site publishes 2.0. The public HF reasoning snapshot contains questions through November 2024; it cannot stand in for the current release. Release-specific data and harness are required.'},
 {'name':"Humanity’s Last Exam / HLE-Diamond",'kind':'judge','source':'https://github.com/centerforaisafety/hle','detail_ru':'Оригинальный HLE использует отдельную модель-судью и calibration metrics. HLE-Diamond — другой набор; нельзя выдавать exact match по HLE за Diamond score. Judge pipeline пока не подключён.','detail_en':'Original HLE uses a separate judge model and calibration metrics. HLE-Diamond is a different set; exact matching HLE is not a Diamond score. Judge pipeline not connected.'},
 {'name':'ArXivMath · October 2026 / ArXivLean · September 2026','kind':'judge','source':'https://matharena.ai/competitions','detail_ru':'Свежая исследовательская математика: сложные ответы либо Lean 4.34.1 со strict comparator. Обычный Math-Verify не покрывает все такие задачи; отдельный evaluator не подключён.','detail_en':'Recent research mathematics: complex answers or Lean 4.34.1 with a strict comparator. Plain Math-Verify does not cover all these tasks; dedicated evaluator not connected.'},
 {'name':'Artificial Analysis Index v5 · private / held-out','kind':'private','source':'https://artificialanalysis.ai/articles/artificial-analysis-intelligence-index-v5','detail_ru':'FrontierCode 2.0, CritPt v2 hard subset и другие закрытые evaluations нельзя воспроизвести локально без доступа. В индекс также входят HLE-Diamond, AA-Omniscience v1.1, AA-Briefcase, AutomationBench-AA, GDP.pdf и Terminal-Bench-Science.','detail_en':'FrontierCode 2.0, CritPt v2 hard subset and other held-out evaluations cannot be reproduced locally without access. Also includes HLE-Diamond, AA-Omniscience v1.1, AA-Briefcase, AutomationBench-AA, GDP.pdf and Terminal-Bench-Science.'},
]


def bbeh(lm,task,c,kwargs,output,cancelled):
    import json,itertools
    from pathlib import Path
    from huggingface_hub import hf_hub_download
    from .extra_tasks import generate,raw_result
    from .vendor.bbeh import evaluate_correctness
    path=hf_hub_download('BBEH/bbeh','bbeh_data.json',repo_type='dataset',revision=BBEH_REVISION)
    data=json.loads(Path(path).read_text())
    if task=='bbeh_mini':data=[r for r in data if r['mini']]
    groups={}
    for row in data:groups.setdefault(row['task'],[]).append(row)
    records=[];domain_scores={};domain_counts={}
    for domain,rows in sorted(groups.items()):
        chosen=rows[:c['limit']] if c['limit'] else rows;scored=[]
        for i,row in enumerate(chosen):
            if cancelled():raise InterruptedError('Stopped by user')
            # Exact dataset input, no reference answer or additional CoT examples.
            response=generate(lm,row['input'],kwargs,{**c,'_trace_doc_id':f'{domain}:{i}'})
            score=int(evaluate_correctness(response,row['target']));scored.append(score)
            records.append({'doc_id':f'{domain}:{i}','domain':domain,'prompt':row['input'],'target':row['target'],'response':response,'scores':{'exact_match':score}})
        domain_scores[domain]=sum(scored)/len(scored);domain_counts[domain]={'original':len(rows),'effective':len(chosen)}
    values={'exact_match':sum(r['scores']['exact_match'] for r in records)/len(records),'task_macro_accuracy':sum(domain_scores.values())/len(domain_scores)}
    raw=raw_result(task,values,records,len(data),{'commit':BBEH_COMMIT,'dataset_revision':BBEH_REVISION,'verifier':'official evaluate_correctness','prompt_variant':'verbatim_dataset_input','subset':'mini' if task=='bbeh_mini' else 'full','limit_semantics':'per_domain','domain_scores':domain_scores,'domain_counts':domain_counts,'generation_kwargs':kwargs,'num_fewshot':0})
    # Keep domain metrics inspectable without claiming the prefix is the full benchmark.
    for domain,score in domain_scores.items():
        leaf=task+'/'+domain;raw['results'][leaf]={'exact_match,none':score};raw['n-samples'][leaf]=domain_counts[domain];raw['higher_is_better'][leaf]={'exact_match':True}
    return raw


def matharena(lm,task,c,kwargs,output,cancelled):
    from datasets import load_dataset
    from math_verify import parse,verify
    from .extra_tasks import generate,raw_result
    repo,sha=MATH_DATA[task];data=load_dataset(repo,revision=sha,split='train')
    groups={}
    for row in data:groups.setdefault(str(row.get('level','all')),[]).append(row)
    records=[];group_counts={}
    for level,rows in sorted(groups.items()):
        chosen=rows[:c['limit']] if c['limit'] else rows;group_counts[level]={'original':len(rows),'effective':len(chosen)}
        for row in chosen:
            if cancelled():raise InterruptedError('Stopped by user')
            reference=parse('\\boxed{'+str(row['answer'])+'}')
            if not reference:raise ValueError('Reference cannot be parsed by this Math-Verify protocol; no synthetic zero score is assigned')
            prompt='Solve the following problem. Put your final answer in \\boxed{}.\n'+row['problem']
            identifier=f"{level}:{row['problem_idx']}";response=generate(lm,prompt,kwargs,{**c,'_trace_doc_id':identifier})
            score=int(verify(reference,parse(response)))
            records.append({'doc_id':identifier,'level':level,'prompt':prompt,'target':row['answer'],'response':response,'scores':{'math_verify':score}})
    return raw_result(task,{'math_verify':sum(r['scores']['math_verify'] for r in records)/len(records)},records,len(data),{'commit':'Math-Verify-0.9.0','dataset_revision':sha,'dataset':repo,'dataset_fingerprint':data._fingerprint,'group_counts':group_counts,'limit_semantics':'per_level' if 'level' in data.column_names else 'per_dataset','prompt_variant':'studio_matharena_boxed_v1','generation_kwargs':kwargs,'num_fewshot':0,'comparison_note':'Studio Math-Verify protocol; not the MathArena leaderboard evaluator or repeated-sampling score.'})

# Implemented adapters use separate runtimes; these are not single-turn lm-eval IDs.
for _row,_identifier in zip(LANDSCAPE[:4],['terminal_bench_41','swe_pro_v2','arc_agi_3','tau_bench_20']):
    _row['benchmark_id']=_identifier
    _row['detail_ru']='Адаптер подключён во вкладке «Агентские проверки». Установите runtime, выберите endpoint-модель и проверьте среду. '+{'terminal_bench_41':'Harbor / Terminus-2, Docker; GPU-задачам нужен NVIDIA Container Toolkit.','swe_pro_v2':'Публичный V2 и HARD-51: официальный HostMiniSweAgent и regrade патча в свежем контейнере.','arc_agi_3':'Официальный ARC SDK и scorecard; Studio JSON agent с видимой сеткой.','tau_bench_20':'Закреплённый τ-bench 2.0 text manifest с отдельной моделью пользователя. Voice не подменяется текстом.'}[_identifier]
    _row['detail_en']='Adapter connected under Agent benchmarks. Install runtime, choose an endpoint model and check the environment. '+{'terminal_bench_41':'Harbor / Terminus-2, Docker; GPU tasks require NVIDIA Container Toolkit.','swe_pro_v2':'Public V2 / HARD-51: official HostMiniSweAgent and fresh-container patch regrade.','arc_agi_3':'Official ARC SDK and scorecard; Studio JSON agent observes visible grids.','tau_bench_20':'Pinned tau-bench 2.0 text manifest with an explicit simulated-user model; not a voice evaluation.'}[_identifier]
LANDSCAPE[1]['name']='SWE-bench Pro V2 · Public / HARD-51'
