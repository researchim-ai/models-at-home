"""Runs only in the restricted container. No generated code is executed on the host."""
import contextlib
import copy
import io
import json
import sys
import time


def evaluate(payload):
    if payload['engine']=='livecodebench':
        from lcb_runner.benchmarks.code_generation import CodeGenerationProblem
        from lcb_runner.evaluation.compute_code_generation_metrics import check_correctness
        from dataclasses import fields
        problem=CodeGenerationProblem(**{f.name:payload['problem'][f.name] for f in fields(CodeGenerationProblem)})
        cases=problem.get_evaluation_sample()
        outcomes,metadata=check_correctness(cases,payload['solution'],timeout=6,debug=False)
        # -1/-2 are failure codes, not truthy passes.
        return {'passed':bool(len(outcomes)) and all(x==True for x in outcomes),'tests':len(outcomes),'outcomes':[bool(x==True) for x in outcomes],'metadata':metadata}
    from evalplus.eval import untrusted_check,PASS
    from evalplus.eval._special_oracle import MBPP_OUTPUT_NOT_NONE_TASKS
    problem=payload['problem'];namespace={}
    if payload['dataset']=='mbpp':
        from evalplus.data.mbpp import mbpp_deserialize_inputs
        for kind in ('base','plus'):problem[kind+'_input']=mbpp_deserialize_inputs(problem['task_id'],problem[kind+'_input'])
    exec(problem['prompt']+problem['canonical_solution'],namespace)
    reference=namespace[problem['entry_point']];result={}
    for kind in ('base','plus'):
        expected=[];times=[]
        for args in problem[kind+'_input']:
            started=time.perf_counter();value=reference(*copy.deepcopy(args));times.append(time.perf_counter()-started)
            if problem['entry_point'] in MBPP_OUTPUT_NOT_NONE_TASKS:value=value is not None
            expected.append(value)
        status,details=untrusted_check(payload['dataset'],payload['solution'],problem[kind+'_input'],problem['entry_point'],expected,problem['atol'],times,fast_check=False)
        result[kind]={'passed':status==PASS,'status':status,'tests':len(details)}
    result['passed']=result['base']['passed'] and result['plus']['passed']
    return result


if __name__=='__main__':
    payload=json.load(sys.stdin)
    with contextlib.redirect_stdout(io.StringIO()):result=evaluate(payload)
    print(json.dumps(result,default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x)))
