import pytest

from backend.services.metrics import snapshot
from backend.services.trainers import profile


def test_repeated_phases_and_buffer_only_step(monkeypatch):
    stamps = iter([0, 1, 3, 5, 6, 8, 10, 11, 12, 14])
    monkeypatch.setattr(profile, 'perf_counter', lambda: next(stamps))
    timer = profile.TrainingProfile()
    for stage in ['prepare', 'generate', 'reward', 'generate', 'score', 'gradients', 'optimizer']:
        timer.phase(stage)
    timer.generated = 15
    first = timer.finish(4)
    assert first['last']['tokens_per_second'] == 5
    assert first['last']['phases_ms']['generate'] == 3000
    assert first['mean'] == first['last']
    assert first['peak_allocated_mib'] is None

    timer.phase('gradients')
    second = timer.finish(2)
    assert second['last'] == {'tokens_per_second': None, 'phases_ms': {'gradients': 2000}}
    assert second['mean']['phases_ms']['generate'] == 1500
    assert second['mean']['tokens_per_second'] == 5
    assert sum(second['mean']['phases_ms'].values()) == 6500
    assert second['steps'] == 2 and second['scoring_limit'] == 2
    assert not timer.marks
    assert snapshot({'training_profile': second})['training_profile'] == second


def test_rate_is_weighted_by_generation_time(monkeypatch):
    stamps = iter([0, 1, 4, 7])
    monkeypatch.setattr(profile, 'perf_counter', lambda: next(stamps))
    timer = profile.TrainingProfile()
    for _ in range(2):
        timer.phase('generate')
        timer.generated = 9
        result = timer.finish(1)
    assert result['last']['tokens_per_second'] == 3
    assert result['mean']['tokens_per_second'] == pytest.approx(4.5)
