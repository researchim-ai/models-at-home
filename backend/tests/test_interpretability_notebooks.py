import json
import time
import pytest
from backend.services import notebook_runtime as runtime
from scripts.build_interpretability_notebooks import ROOT, STUDIES


def test_interpretability_files_and_language_parity():
    import nbformat
    assert len(STUDIES)==7
    assert len(list(ROOT.glob('*/*.ipynb')))==14
    for study in STUDIES:
        documents=[json.loads((ROOT/lang/f"{study['slug']}.ipynb").read_text()) for lang in ['ru','en']]
        for doc in documents:
            nbformat.validate(nbformat.from_dict(doc))
            assert doc['metadata']['studio']['track']=='interpretability'
            assert doc['metadata']['studio']['topic']=='interpretability'
            assert all(not cell.get('outputs') for cell in doc['cells'])
            text='\n'.join(cell['source'] for cell in doc['cells'] if cell['cell_type']=='markdown')
            assert '$$' in text and doc['metadata']['studio']['paper']['url'] in text
            code=[cell['source'] for cell in doc['cells'] if cell['cell_type']=='code']
            assert len(code)>=5 and sum('assert ' in c for c in code)>=3
        assert [c['source'] for c in documents[0]['cells'] if c['cell_type']=='code']==[c['source'] for c in documents[1]['cells'] if c['cell_type']=='code']


@pytest.mark.parametrize('slug',[study['slug'] for study in STUDIES])
def test_interpretability_actual_kernel(slug,tmp_path):
    pytest.importorskip('torch');pytest.importorskip('ipykernel')
    doc=json.loads((ROOT/'en'/f'{slug}.ipynb').read_text())
    session=runtime.start(tmp_path,slug)
    try:
        for cell in doc['cells']:
            if cell['cell_type']!='code':continue
            runtime.get(session['id']).execute(cell['source'],cell['id'])
            deadline=time.monotonic()+45
            while True:
                state=runtime.get(session['id']).snapshot()
                if state['execution']['status']!='running':break
                assert time.monotonic()<deadline,(slug,cell['id'])
                time.sleep(.05)
            assert state['execution']['status']=='ok',(slug,cell['id'],state)
            if 'plt.show()' in cell['source']:assert any('image/png' in output.get('data',{}) for output in state['execution']['outputs'])
    finally:runtime.stop(session['id'])


def test_interpretability_catalog(client,monkeypatch):
    from backend.routes import notebooks
    monkeypatch.setattr(notebooks, 'bundled_runtime_root', lambda: None)
    monkeypatch.setattr(notebooks,'NOTEBOOKS_DIR',ROOT)
    for lang in ['ru','en']:
        entries=client.get('/api/notebooks/library',params={'lang':lang}).json()['notebooks']
        assert len(entries)==7
        assert all(entry['track']=='interpretability' and entry['paper'] for entry in entries)
