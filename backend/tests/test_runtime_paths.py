import json
import os
from pathlib import Path
import subprocess
import sys
import time
from backend.paths import bundled_runtime_root,runtime_pythonpath
from backend.services import processes,notebook_runtime


def test_workspace_override_does_not_move_the_bundled_code(client,workspace):
    assert bundled_runtime_root() is not None
    assert bundled_runtime_root()!=workspace
    value=client.post('/api/models/estimate-memory',json={'model_type':'home','hidden_size':32,'num_layers':1,'n_heads':4,'vocab_size':64,'seq_len':16}).json()
    assert not value.get('error'),value
    assert value['params']>0


def test_worker_imports_runtime_from_an_empty_workspace(tmp_path):
    run=tmp_path/'run';run.mkdir();(run/'metrics.json').write_text('{"status":"running"}')
    env=dict(os.environ);env.pop('PYTHONPATH',None);env['MODELS_AT_HOME_ROOT']=str(tmp_path)
    code='import homellm, json; print(json.dumps({"source":homellm.__file__}))'
    process=processes.launch(run,[sys.executable,'-c',code],cwd=tmp_path,env=env)
    assert process.wait(timeout=15)==0,(run/'stderr.log').read_text()
    value=json.loads((run/'stdout.log').read_text())
    assert Path(value['source']).is_relative_to(bundled_runtime_root())


def test_notebook_kernel_can_import_the_same_runtime(tmp_path):
    session=notebook_runtime.start(tmp_path,'runtime-test')
    try:
        notebook_runtime.get(session['id']).execute('import homellm; print(homellm.__file__)','runtime')
        deadline=time.monotonic()+20
        while time.monotonic()<deadline:
            state=notebook_runtime.get(session['id']).snapshot()
            if state['execution']['status']!='running':break
            time.sleep(.05)
        assert state['execution']['status']=='ok',state
        assert str(bundled_runtime_root()) in str(state['execution']['outputs'])
    finally:notebook_runtime.stop(session['id'])


def test_backend_catalog_does_not_import_optional_engines_into_api(monkeypatch):
    from backend.routes import chat
    chat.compatible_optional_backends.cache_clear()
    monkeypatch.setattr('importlib.util.find_spec',lambda name:object())
    calls=[]
    def check(args,**kwargs):
        calls.append(args);return subprocess.CompletedProcess(args,1,'','incompatible optional engine')
    monkeypatch.setattr(subprocess,'run',check)
    assert chat.available_backends()=={'backends':['transformers']}
    assert len(calls)==2 and all(args[0]==sys.executable for args in calls)
    chat.compatible_optional_backends.cache_clear()


def test_research_probe_in_a_cold_worker_with_separate_workspace(client, workspace):
    # Exercise the real subprocess, not an in-process model warmed by pytest imports.
    recipe = json.loads((Path(__file__).resolve().parents[2] / 'examples/model-builder/looped-transformer.json').read_text())
    response = client.post('/api/blueprints/research/probe', json={
        'blueprint': recipe, 'profile': {'steps': 1, 'seq_len': 8}})
    assert response.status_code == 200, response.text
    report = response.json()
    assert report['optimizer_steps'] == 1
    assert report['weight_update_norm'] > 0


def test_shipped_lessons_remain_visible_and_edits_stay_in_workspace(client, workspace, monkeypatch):
    from backend.routes import notebooks
    monkeypatch.setattr(notebooks, 'NOTEBOOKS_DIR', workspace / 'notebooks')
    library = client.get('/api/notebooks/library', params={'lang': 'en'}).json()['notebooks']
    lesson = next(item for item in library if item['path'] == 'lessons/en/01-training.ipynb')
    source = bundled_runtime_root() / 'notebooks' / lesson['path']
    original = source.read_bytes()
    loaded = client.get('/api/notebooks/document', params={'path': lesson['path']}).json()
    loaded['notebook']['metadata']['audit'] = True
    saved = client.put('/api/notebooks/document', json=loaded)
    assert saved.status_code == 200, saved.text
    assert (workspace / 'notebooks' / lesson['path']).is_file()
    assert source.read_bytes() == original
    assert client.get('/api/notebooks/document', params={'path': lesson['path']}).json()['notebook']['metadata']['audit']
    assert client.put('/api/notebooks/document', json=loaded).status_code == 409
    docs = client.get('/api/study/index', params={'lang': 'en'}).json()['documents']
    assert docs
    assert client.get('/api/study/document', params={'path': docs[0]['path']}).json()['content']


def test_agent_run_catalog_uses_studio_workspace(client, workspace):
    run = workspace / '.runs' / 'vla_audit'
    run.mkdir(parents=True)
    (run / 'metrics.json').write_text(json.dumps({'status': 'completed', 'current_step': 2}))
    (run / 'config.json').write_text(json.dumps({'stage': 'vla_sft'}))
    value = client.get('/api/agent/runs').json()
    assert any(item['run_id'] == 'vla_audit' for item in value['runs']), value


def test_agent_stop_refuses_a_live_pid_without_worker_identity(client, workspace):
    run = workspace / '.runs' / 'unverified'
    run.mkdir(parents=True)
    (run / 'config.json').write_text('{}')
    (run / 'pid').write_text(str(os.getpid()))
    response = client.post('/api/agent/runs/unverified/stop')
    assert response.status_code == 409, response.text
    assert (run / 'pid').read_text() == str(os.getpid())


def test_agent_stop_uses_the_owned_studio_worker(client, workspace):
    run = workspace / '.runs' / 'owned'
    run.mkdir(parents=True)
    (run / 'config.json').write_text('{}')
    (run / 'metrics.json').write_text('{"status":"running"}')
    child = processes.launch(run, [sys.executable, '-c', 'import time; time.sleep(30)'], cwd=workspace, env=dict(os.environ))
    response = client.post('/api/agent/runs/owned/stop')
    assert response.status_code == 200 and response.json()['stopped'], response.text
    assert child.poll() is not None
    assert json.loads((run / 'metrics.json').read_text())['status'] == 'stopped'


def test_agent_tool_jobs_share_studio_process_lifecycle(client, workspace):
    from backend.routes.agent import _workspace_tools
    tools = _workspace_tools()
    result = tools._spawn_run('agent_owned', [sys.executable, '-c', 'import time; time.sleep(30)'],
                              dict(os.environ), 'sft', {'stage': 'sft'})
    run = workspace / result['run_dir']
    assert processes.is_owned(run)
    assert (run / 'process.json').is_file()
    assert tools.stop_run('agent_owned')['stopped']
    assert not processes.is_owned(run)
