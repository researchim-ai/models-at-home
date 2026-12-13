"""Modern public benchmark contracts, upstream scoring, and explicit non-runnable frontier research."""
import json
from pathlib import Path
from backend.services.benchmarking import frontier,catalog
from backend.services.benchmarking.vendor.bbeh import evaluate_correctness


def test_bbeh_uses_official_extraction_not_answer_substring():
    assert evaluate_correctness('Reasoning. The final answer is: \\boxed{4}.','4')
    assert evaluate_correctness('The answer is: (A)','a')
    assert not evaluate_correctness('I thought 4 but The final answer is: 3.','4')
    assert not evaluate_correctness('The final answer is: 2, 3, 5','2,3,4')


def test_bbeh_limits_each_domain_and_reports_macro_and_micro(tmp_path,monkeypatch):
    import huggingface_hub
    from backend.services.benchmarking import extra_tasks
    path=tmp_path/'bbeh.json';path.write_text(json.dumps([
       {'task':'logic','input':'Question 1','target':'4','mini':True},
       {'task':'logic','input':'Question 2','target':'4','mini':False},
       {'task':'spatial','input':'Question 3','target':'3','mini':True}]))
    monkeypatch.setattr(huggingface_hub,'hf_hub_download',lambda *a,**k:str(path))
    prompts=[]
    def generate(lm,prompt,kwargs,c):prompts.append(prompt);return 'The final answer is: 4'
    monkeypatch.setattr(extra_tasks,'generate',generate)
    r=frontier.bbeh(None,'bbeh_full',{'limit':1},{},tmp_path,lambda:False)
    assert prompts==['Question 1','Question 3']
    assert r['results']['bbeh_full']['task_macro_accuracy,none']==.5
    assert r['n-samples']['bbeh_full']=={'original':3,'effective':2}
    assert r['configs']['bbeh_full']['limit_semantics']=='per_domain'
    assert r['versions']['bbeh_full']==frontier.BBEH_COMMIT


def test_matharena_limits_each_level_and_keeps_gold_out_of_prompt(monkeypatch,tmp_path):
    from datasets import Dataset
    from backend.services.benchmarking import extra_tasks
    import datasets
    d=Dataset.from_list([{'problem_idx':1,'problem':'Compute 2 plus 2','answer':'4','level':1},{'problem_idx':2,'problem':'Compute 3 plus 3','answer':'6','level':1},{'problem_idx':3,'problem':'Compute 8 divided by 2','answer':'4','level':2}])
    monkeypatch.setattr(datasets,'load_dataset',lambda *a,**k:d)
    monkeypatch.setattr(extra_tasks,'generate',lambda lm,p,kwargs,c:'\\boxed{4}')
    r=frontier.matharena(None,'smallmath_2026_math_verify',{'limit':1},{},tmp_path,lambda:False)
    assert r['results']['smallmath_2026_math_verify']['math_verify,none']==1
    assert r['n-samples']['smallmath_2026_math_verify']['effective']==2
    assert r['configs']['smallmath_2026_math_verify']['limit_semantics']=='per_level'
    assert all('Compute' in s['prompt'] and s['target'] not in s['prompt'] for s in r['samples']['smallmath_2026_math_verify'])


def test_frontier_landscape_never_masquerades_as_runnable_tasks():
    assert all(row['name'] not in catalog.TASKS for row in frontier.LANDSCAPE)
    assert all(row['kind'] in ('private','judge','release','agent') for row in frontier.LANDSCAPE)
    modern=next(p for p in catalog.PRESETS if p['id']=='modern')
    assert {'bbeh_mini','hmmt_feb_2026_math_verify','smallmath_2026_math_verify'}<=set(modern['tasks'])
    assert catalog.TASKS['bbh']['era']=='reference'
    assert catalog.TASKS['evalplus_humaneval']['era']=='reference'
