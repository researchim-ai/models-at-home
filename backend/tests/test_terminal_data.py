import json
from pathlib import Path
import pytest
from backend.routes.environments import DataRequest
from backend.services.environments.agent_data import prepare,normalize
from backend.services.environments.data_catalog import dataset
from backend.services.environments.terminal_data import SOURCES


def config(identifier='openthoughts-agent-sft'):
    return DataRequest(mode='hub',dataset_id=identifier,validation_fraction=0).model_dump()


def test_terminal_catalog_selects_training_sources_not_benchmark_tasks(client):
    cards=[row for row in client.get('/api/environments/data/catalog').json()['datasets'] if row['category']=='terminal']
    assert len(cards)==6 and all(row['split']=='train' for row in cards)
    assert all('Terminal-Bench' not in row['repo'] for row in cards)
    assert {row['subset'] for row in cards if row['repo']=='nvidia/Nemotron-Terminal-Corpus'}=={'dataset_adapters','skill_based_easy','skill_based_medium','skill_based_mixed'}


def test_terminal_trace_keeps_command_batches_feedback_teacher_and_task_group(tmp_path):
    action=json.dumps({'analysis':'Inspect files','commands':[{'keystrokes':'ls -la\n','duration':1}]})
    row={'task':'task-1','model':'source-teacher','agent':'terminus-2','conversations':[{'role':'system','content':'Use a terminal'},{'role':'user','content':'Find a file'},{'role':'assistant','content':action},{'role':'user','content':'terminal output: file.txt'},{'role':'assistant','content':'done'}]}
    result=prepare(config(),tmp_path/'out',tmp_path/'metrics.json',rows=[row,{**row,'episode':'other-attempt'}])
    data=[json.loads(line) for line in Path(result['train_path']).read_text().splitlines()]
    assert len(data)==4 and len({item['source_group'] for item in data})==1
    assert data[0]['response']==action and 'terminal output' in data[1]['prompt']
    assert data[0]['trace_metadata']['teacher']=='source-teacher' and not data[0]['trace_metadata']['locally_executed']
    assert 'verification' not in data[0]


def test_pivot_trains_only_expected_next_action_and_groups_by_task(tmp_path):
    context=[{'role':'user','content':'Task'},{'role':'assistant','content':'earlier action'},{'role':'user','content':'old command output'}]
    row={'task_name':'shared-task','uuid':'row-1','responses_create_params':{'input':context},'expected_answer':'next command','metadata':{'teacher_model':'teacher','source_trajectory_uid':'trajectory-1'}}
    result=prepare(config('nemotron-terminal-pivot'),tmp_path/'out',tmp_path/'metrics.json',rows=[row,{**row,'uuid':'row-2','expected_answer':'another command','metadata':{'source_trajectory_uid':'trajectory-2'}}])
    data=[json.loads(line) for line in Path(result['train_path']).read_text().splitlines()]
    assert len(data)==2 and {item['response'] for item in data}=={'next command','another command'}
    assert 'earlier action' in data[0]['prompt'] and data[0]['source_group']==data[1]['source_group']
    assert data[0]['trace_metadata']['training_unit']=='next_action'
    assert not data[0]['trace_metadata']['live_judge_connected']


@pytest.mark.parametrize('schema,row',[('terminal_trace',{'task':'','conversations':[]}),('terminal_pivot',{'task_name':'task','responses_create_params':{'input':[]},'expected_answer':'answer'})])
def test_incomplete_terminal_records_are_rejected(schema,row):
    with pytest.raises(ValueError):normalize(row,schema,config())



def test_current_terminus_is_not_advertised_as_a_keyless_local_docker_environment(client):
    from backend.services.environments.openenv_profiles import DOCKER_REPOS
    assert 'openenv/terminus_env' not in DOCKER_REPOS
    with pytest.raises(ValueError,match='E2B_API_KEY'):
        DataRequest(mode='generate',generator='openenv',openenv_demo=False,openenv_docker=True,environment_repo='openenv/terminus_env',limit=1,policy_mode='model',policy_model='local')
    card=next(row for row in client.get('/api/environments/data/catalog').json()['frameworks'] if row['id']=='terminus-terminal')
    assert card['openenv_wrapper'] and 'docker_repo' not in card and 'E2B' in card['setup_note']
