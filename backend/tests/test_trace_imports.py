import json
from pathlib import Path
import pytest
from backend.routes.environments import DataRequest
from backend.services.environments.agent_data import normalize,prepare


def test_atif_tool_results_and_reasoning_become_causal_context(tmp_path):
    row={'schema_version':'ATIF-v1.8','session_id':'s1','steps':[{'source':'user','message':'Fix task'},{'source':'agent','message':'Execute test','reasoning_content':'Check current behavior','tool_calls':[{'function_name':'bash','arguments':{'command':'pytest'}}],'observation':{'results':[{'source_call_id':'call1','content':'1 test failed'}]}},{'source':'agent','message':'Repair now'}]}
    c=DataRequest(mode='import',local_path='not-read.json',import_format='harbor').model_dump()
    examples=normalize(row,'custom',c)
    assert len(examples)==2 and '1 test failed' not in examples[0]['prompt'] and '1 test failed' in examples[1]['prompt']
    assert 'Check current behavior' in examples[0]['response'] and 'tool_calls' in examples[0]['response']
    root=tmp_path/'harbor';folder=root/'trial/agent';folder.mkdir(parents=True);(folder/'trajectory.json').write_text(json.dumps(row))
    result=prepare({**c,'local_path':str(root),'validation_fraction':0},tmp_path/'prepared',tmp_path/'metrics.json')
    assert result['counts']['train']==2 and result['invalid']==0


def test_tau2_json_container_and_verifiers_export(tmp_path):
    messages=[{'role':'user','content':'Task'},{'role':'assistant','content':'tool','tool_calls':[{'name':'lookup'}]},{'role':'tool','content':'result'},{'role':'assistant','content':'Answer'}]
    path=tmp_path/'tau.json';path.write_text(json.dumps({'simulations':[{'task_id':'task1','messages':messages,'reward_info':{'reward':1}}]}))
    c=DataRequest(mode='import',local_path=str(path),import_format='tau2',validation_fraction=0).model_dump()
    result=prepare(c,tmp_path/'out',tmp_path/'metrics.json')
    assert result['counts']['train']==2
    row={'prompt':messages[:1],'completion':messages[1:],'reward':.5}
    examples=normalize(row,'custom',{**c,'import_format':'verifiers'})
    assert examples[0]['trace_metadata']['reward']==.5
    with pytest.raises(ValueError,match='upstream SFT export'):normalize({'trace':{'nodes':[]}},'custom',{**c,'import_format':'verifiers'})


def test_openenv_request_rejects_invalid_policies_and_reset_payload():
    with pytest.raises(ValueError,match='require a model'):DataRequest(mode='generate',generator='openenv',openenv_demo=False,limit=3)
    with pytest.raises(ValueError,match='Reset options'):DataRequest(mode='generate',generator='openenv',environment_reset='[]',limit=3)
    with pytest.raises(ValueError,match='1,000'):DataRequest(mode='generate',generator='openenv',limit=1000,rollout_steps=64)
    assert DataRequest(mode='generate',generator='openenv',limit=3,rollout_steps=1).openenv_demo
