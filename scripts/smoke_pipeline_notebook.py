"""Run a freshly exported local smoke pipeline in IPython, including its train cell."""
from contextlib import chdir
import json

import nbformat
from IPython.core.interactiveshell import InteractiveShell


def verify_notebook(client, root, kind, settings):
    response = client.post(f'/api/training/notebook/{kind}', json=settings)
    assert response.status_code == 200, response.text[:500]
    notebook = response.json()
    nbformat.validate(notebook)
    shell = InteractiveShell.instance()
    with chdir(root):
        for cell in notebook['cells']:
            if cell['cell_type'] == 'code':
                shell.run_cell(cell['source']).raise_error()
        assert shell.user_ns['START_TRAINING'] is False
        shell.run_cell('result = pipeline("train")').raise_error()
        output = shell.user_ns['result']
        if any('def inspect_update(' in c['source'] for c in notebook['cells']):
            update = shell.user_ns['inspect_update'](output)
            assert update and update['rows'] and update['tokens'] > 0
            assert len(update['rows'][0]['ids']) == len(update['rows'][0]['current'])
    path, = output.glob('models-at-home/.runs/*/metrics.json')
    metrics = json.loads(path.read_text())
    assert metrics['status'] == 'completed', metrics.get('error')
    if settings.get('vision_component'):
        profile = metrics['training_profile']
        assert profile['steps'] == settings['max_steps']
        assert all(profile['mean']['phases_ms'][phase] > 0 for phase in ('prepare', 'gradients', 'optimizer'))
    if notebook['metadata']['studio']['stage'] in ('sft', 'vlm_sft', 'pretrain', 'continual_pretrain', 'vlm_pretrain'):
        assert metrics['loss_history']
        cfg = json.loads((path.parent/'config.json').read_text())
        assert cfg.get('peft_variant','lora') == settings.get('peft_variant','lora')
        if cfg.get('peft_variant')=='adalora':
            assert metrics['adalora_step']==settings['max_steps']
        if settings.get('optimizer') in ('galore', 'muon', 'adafactor'):
            assert cfg['optimizer'] == metrics['optimizer'] == settings['optimizer']
            assert metrics['optimizer_state_mib'] > 0
        print('PASS notebook', kind, cfg.get('tuning_method'), cfg.get('optimizer'), flush=True)
        return
    if kind == 'vla':
        assert metrics['offline_method'] == settings['offline_method']
        assert max(metrics['grad_norm_history']) > 0
        print('PASS notebook', kind, metrics['offline_method'], flush=True)
        return
    assert metrics['native_algorithm'] == settings['grpo_algorithm']
    assert max(metrics['grad_norm_history']) > 0
    print('PASS notebook', kind, metrics['native_algorithm'], metrics.get('ngu'), flush=True)
