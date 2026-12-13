"""Single-interpreter and auditable metadata regression tests (no network/GPU)."""
import base64, csv, hashlib, io, sys, zipfile
from pathlib import Path
import pytest
from backend.services import runtime_environment as runtime
from backend.services import gem_compat


def test_default_runtime_and_installation_preserve_core(monkeypatch):
    monkeypatch.delenv('MAH_TEST_PYTHON', raising=False)
    assert runtime.python_command('MAH_TEST_PYTHON') == sys.executable
    command = runtime.pip_install_command(['openenv==0.10.0'])
    assert command[:4] == [sys.executable, '-m', 'pip', 'install']
    constraints = Path(command[command.index('--constraint') + 1])
    assert constraints.is_file() and 'transformers==5.17.0' in constraints.read_text()
    assert command[-1] == 'openenv==0.10.0'
    monkeypatch.setenv('MAH_TEST_PYTHON', '/does/not/exist')
    with pytest.raises(ValueError): runtime.python_command('MAH_TEST_PYTHON')


def test_gem_derivative_preserves_sources_and_rebuilds_record(tmp_path, monkeypatch):
    output = io.BytesIO()
    with zipfile.ZipFile(output, 'w') as archive:
        archive.writestr('gem/__init__.py', 'VALUE = 42\n')
        archive.writestr('gem_llm-0.1.0.dist-info/METADATA', 'Metadata-Version: 2.1\nName: gem-llm\nVersion: 0.1.0\nRequires-Python: >=3.10, <=3.12\nRequires-Dist: math-verify[antlr4_13_2]\n')
        archive.writestr('gem_llm-0.1.0.dist-info/LICENSE', 'upstream license')
    raw = output.getvalue()
    monkeypatch.setattr(gem_compat, 'SOURCE_SHA256', hashlib.sha256(raw).hexdigest())
    monkeypatch.setattr(gem_compat.urllib.request, 'urlopen', lambda *a, **kw: io.BytesIO(raw))
    wheel = gem_compat.build_wheel(tmp_path)
    with zipfile.ZipFile(wheel) as archive:
        prefix = 'gem_llm-0.1.0+mah.1.dist-info/'
        assert archive.read('gem/__init__.py') == b'VALUE = 42\n'
        assert archive.read(prefix + 'LICENSE') == b'upstream license'
        metadata = archive.read(prefix + 'METADATA').decode()
        assert 'Requires-Python: >=3.10,<3.13' in metadata
        assert 'Requires-Dist: math-verify[antlr4-9-3]==0.9.0' in metadata
        for name, digest, size in csv.reader(io.StringIO(archive.read(prefix + 'RECORD').decode())):
            if not digest: continue
            value = archive.read(name)
            assert int(size) == len(value)
            assert digest == 'sha256=' + base64.urlsafe_b64encode(hashlib.sha256(value).digest()).rstrip(b'=').decode()
    monkeypatch.setattr(gem_compat, 'SOURCE_SHA256', 'bad')
    with pytest.raises(ValueError, match='SHA256'): gem_compat.build_wheel(tmp_path)


def test_tau_metadata_port_keeps_pinned_sources(tmp_path):
    from backend.services.agent_benchmarking.runtime import compatible_tau_source
    upstream = tmp_path/'tau'; upstream.mkdir()
    original = 'version = "2.0.0"\ndependencies = ["litellm>=1.80.15,<1.82.7"]\n'
    (upstream/'pyproject.toml').write_text(original)
    (upstream/'source.py').write_text('VALUE = 42\n')
    (upstream/'LICENSE').write_text('MIT')
    target = compatible_tau_source(upstream)
    assert (upstream/'pyproject.toml').read_text() == original
    assert (target/'source.py').read_bytes() == (upstream/'source.py').read_bytes()
    assert (target/'LICENSE').read_text() == 'MIT'
    assert 'litellm>=1.92.0,<2' in (target/'pyproject.toml').read_text()
    assert '2.0.0+mah.1' in (target/'pyproject.toml').read_text()
    (upstream/'pyproject.toml').write_text('unexpected')
    with pytest.raises(ValueError, match='reviewed'): compatible_tau_source(upstream)
