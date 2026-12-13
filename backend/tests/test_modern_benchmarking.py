"""Protocol correctness and official verifier controls, including optional real Docker tests."""
import json
from pathlib import Path
import pytest
from backend.routes.lab import BenchmarkRequest
from backend.services.benchmarking import catalog,protocol,code_sandbox


def config(**overrides):return {'model_path':'/model','tasks':['mah_aime26'],'context_tokens':65536,'max_new_tokens':2048,**overrides}


def test_modern_catalog_uses_available_pinned_harness_tasks():
    pytest.importorskip('lm_eval')
    from lm_eval.tasks import TaskManager
    manager=TaskManager()
    for task in catalog.TASKS.values():
        if task['engine']=='lm_eval' and task['id']!='mah_aime26':assert task['id'] in manager.all_tasks
    assert catalog.TASKS['mah_aime26']['dataset_source'].endswith('/math-ai/aime26')
    assert catalog.TASKS['longbench2']['generation'] is False


def test_aime_task_budget_is_not_silently_overridden_and_zero_shot_cannot_leak():
    c=BenchmarkRequest(**config(generation_policy='task')).model_dump()
    assert protocol.generation(c,'mah_aime26')['max_gen_toks']==32768
    c['generation_policy']='controlled';assert protocol.generation(c,'mah_aime26')['max_gen_toks']==2048
    with pytest.raises(ValueError,match='zero-shot'):BenchmarkRequest(**config(num_fewshot=3))
    c['generation_policy']='task';c['context_tokens']=2048
    assert protocol.violations(c)


def test_overflow_errors_by_default_and_explicit_truncation_is_counted():
    class LM:
        def tok_encode(self,text):return list(text)
    counters={'context_overflows':0};c={'context_tokens':10,'overflow_policy':'error'}
    with pytest.raises(ValueError,match='no silent truncation'):protocol.check_prompt(LM(),'prompt',{'max_gen_toks':8},c,counters,generating=True)
    c['overflow_policy']='allow_truncation';protocol.check_prompt(LM(),'prompt',{'max_gen_toks':8},c,counters,generating=True)
    assert counters['context_overflows']==2


def test_sampling_and_stop_tokens_are_preserved_in_resolved_protocol():
    c=BenchmarkRequest(**config(sampling='sample',temperature=.6,top_p=.95)).model_dump()
    kwargs=protocol.generation(c,'aime25',{'generation_kwargs':{'until':['</s>']}})
    assert kwargs['do_sample'] is True and kwargs['temperature']==.6 and kwargs['until']==['</s>']
    assert protocol.fingerprint(c,{'task':'items1'})!=protocol.fingerprint(c,{'task':'items2'})
    assert protocol.interval(0,2)[1]>.6


def test_date_windows_are_real_dates():
    with pytest.raises(ValueError):BenchmarkRequest(**config(code_start_date='2026-99-01'))
    with pytest.raises(ValueError):BenchmarkRequest(**config(code_start_date='2026-05-01',code_end_date='2026-01-01'))


def test_official_ifbench_positive_negative_and_loose_controls():
    pytest.importorskip('ifbench')
    from backend.services.benchmarking.extra_tasks import verify_instruction
    row={'instruction_id_list':['keywords:existence'],'kwargs':[{'keywords':['home']}],'prompt':'Say home'}
    assert verify_instruction(row,'home')['prompt_level_strict_acc']==1
    assert verify_instruction(row,'elsewhere')['prompt_level_strict_acc']==0
    row={'instruction_id_list':['change_case:english_capital'],'kwargs':[{}],'prompt':'Uppercase'}
    result=verify_instruction(row,'intro\nTHIS IS A COMPLETE ENGLISH SENTENCE ABOUT THE WEATHER TODAY\noutro')
    assert result['prompt_level_strict_acc']==0 and result['prompt_level_loose_acc']==1


def test_official_aime_and_math_graders_use_final_answers_not_substrings():
    pytest.importorskip('lm_eval')
    from lm_eval.tasks.aime.utils import process_results as aime
    from math_verify import parse,verify
    assert aime({'answer':'42'},[r'We solve it. The answer is $\boxed{42}$.'])['exact_match']==1
    assert aime({'answer':'42'},[r'\boxed{142}'])['exact_match']==0
    assert verify(parse(r'\boxed{\frac12}'),parse(r'\boxed{0.5}')) is True


def test_docker_command_has_no_host_mounts_credentials_or_network():
    command=code_sandbox.command('mah-test')
    assert command[command.index('--network')+1]=='none'
    assert '--read-only' in command and '--cap-drop' in command
    assert not any(token in command for token in ['--privileged','--volume','-v','--env-file'])
    assert command[command.index('--user')+1]=='65534:65534'


def test_real_docker_graders_pass_correct_and_fail_wrong_and_preserve_mbpp_types(tmp_path):
    if not code_sandbox.status()['ready']:pytest.skip('Optional benchmark Docker image is not installed')
    p={'task_id':'HumanEval/smoke','prompt':'def add(a,b):\n    """Sum."""\n','canonical_solution':'    return a+b\n','entry_point':'add','atol':0,'base_input':[[1,2]],'plus_input':[[4,9]]}
    right=code_sandbox.grade({'engine':'evalplus','dataset':'humaneval','problem':p,'solution':'def add(a,b): return a+b'},tmp_path,lambda:False)
    wrong=code_sandbox.grade({'engine':'evalplus','dataset':'humaneval','problem':p,'solution':'def add(a,b): return a-b'},tmp_path,lambda:False)
    assert right['passed'] is True and wrong['passed'] is False
    p={'task_id':'Mbpp/2','prompt':'','canonical_solution':'def kind(x): return type(x).__name__','entry_point':'kind','atol':0,'base_input':[[[1,2]]],'plus_input':[[[3,4]]]}
    typed=code_sandbox.grade({'engine':'evalplus','dataset':'mbpp','problem':p,'solution':'def kind(x): return "tuple"'},tmp_path,lambda:False)
    assert typed['passed'] is True
    assert not list(tmp_path.iterdir())
