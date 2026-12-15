from dataclasses import replace
from types import SimpleNamespace
import json

import pytest

from backend.services.datasets.text import load_records
from backend.services.diffusion.catalog import MODELS
from backend.services.posttraining import REGISTRY
from backend.services.posttraining.registry import index_modules


def test_guides_match_training_catalog(client):
    guides = client.get('/api/training/guides').json()
    assert set(guides['diffusion']) == {m['family'] for m in MODELS}
    assert set(guides['world']) == {'latent_gru', 'rssm'}
    assert set(guides['vla']) == {'act','smolvla','pi0','openvla','continuous','discrete','hybrid','iql','awac','cql'}
    assert set(guides['stages']) == {'pretrain','continual_pretrain','sft','vlm_sft','vlm_pretrain'}
    for area in guides.values():
        for item in area.values():
            assert item['en']['formula'] == item['ru']['formula']
            for field in ('use', 'experiment', 'diagnostic'):
                assert item['en'][field] != item['ru'][field]


def test_catalog_examples_and_localization(client, tmp_path):
    catalog = client.get('/api/training/objectives').json()
    assert {row['id'] for row in catalog} == set(REGISTRY)
    for row in catalog:
        policy = REGISTRY[row['id']]
        for lang in ('ru', 'en'):
            assert row['guide'][lang] == policy.guide.localized(lang)
        data = tmp_path / 'example.jsonl'
        data.write_text(json.dumps(row['examples']['llm']))
        assert load_records(data, policy.mode)
        assert row['examples']['vlm'] == dict(row['examples']['llm'], image='sky.jpg')


def test_missing_documentation_rejected():
    method = REGISTRY['grpo']
    with pytest.raises(ValueError, match='missing bilingual guide'):
        index_modules([SimpleNamespace(POLICY=replace(method, guide=None))])
    with pytest.raises(ValueError, match='English and Russian'):
        replace(method.guide, diagnostic=('Valid text', '  '))
