import os
from types import SimpleNamespace
from backend.services import system_report as report
from backend.routes import system


def test_storage(tmp_path):
    models = tmp_path / 'models'
    models.mkdir()
    (models/'weights').write_bytes(b'123')
    os.link(models/'weights', models/'alias')
    if os.name != 'nt':
        (models/'cycle').symlink_to(tmp_path, target_is_directory=True)
    data = report.storage(tmp_path)
    assert data['groups']['models'] == {'bytes':3,'files':1}
    assert not data['partial']
    assert report.storage(tmp_path, 1)['partial']


def test_abi_issue_has_no_private_details(client, monkeypatch, tmp_path):
    monkeypatch.setattr(system, 'PROJECT_ROOT', tmp_path)
    monkeypatch.setattr(report.subprocess, 'run', lambda *a, **k: SimpleNamespace(
        returncode=1, stderr='private/path numpy.dtype size changed'))
    reply = client.post('/api/system/diagnostics')
    assert reply.json()['probe'] == dict(ok=False, error='numpy_abi')
    assert 'private/path' not in reply.text
