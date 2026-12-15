import math

import pytest
from pydantic import ValidationError

from backend.services.posttraining import REGISTRY
from backend.services.posttraining.playground import Experiment, simulate
from backend.services.trainers.evaluation import comparison_key


def trial(methods, **kw):
    return Experiment(**dict(dict(methods=methods, rewards=[0, 0, 0, 1], lengths=[1, 2, 3, 4], focus=3), **kw))


@pytest.mark.parametrize('name', REGISTRY)
def test_objective_curve_matches_finite_difference(name):
    policy = REGISTRY[name]
    n = {'teacher':1, 'pairs':2}.get(policy.mode, 4)
    spec = trial([name], rewards=[1] + [0]*(n-1), lengths=list(range(1, n+1)), focus=0, delta=.06)
    result, = simulate(spec)
    assert [len(row) for row in result['gradients']] == spec.lengths
    point = next(row for row in result['curve'] if row['x'] == spec.delta)
    assert point['loss'] == result['loss']
    assert point['gradient'] == pytest.approx(sum(result['gradients'][0]))
    # SDPO uses detached importance weights. Finite differences would differentiate them.
    if policy.base != 'sdpo':
        plus, minus = [simulate(spec.model_copy(update={'delta':spec.delta+d}))[0]['loss'] for d in (.001,-.001)]
        assert point['gradient'] == pytest.approx((plus-minus)/.002, abs=.003, rel=.01)


def test_group_comparison_and_ngu_history():
    a,b,c = simulate(trial(['grpo','dr_grpo','ngu'], expired=4))
    assert a['advantages'] == pytest.approx([-.5,-.5,-.5,1.5])
    assert b['advantages'] == pytest.approx([-.25,-.25,-.25,.75])
    assert c['advantages'][-1] == pytest.approx(.875)
    assert sum(c['advantages']) == pytest.approx(0,abs=1e-6)
    assert a['loss'] == pytest.approx(0)
    assert a['gradients'][-1][0] < 0


def test_clipping_and_kl():
    clipped, = simulate(trial(['grpo'], delta=.5, clip=.2))
    assert sum(clipped['gradients'][-1]) == 0
    regularized, = simulate(trial(['grpo'], delta=.5, clip=.2, kl=.2))
    assert sum(regularized['gradients'][-1]) > 0


def test_online_uses_only_extremes():
    result, = simulate(trial(['online_dpo'], rewards=[0,2,1,-1]))
    assert result['indices'] == [1,3]
    assert result['loss'] == pytest.approx(math.log(2))
    assert result['gradients'][0] == [0.]
    assert simulate(trial(['online_dpo'],rewards=[1]*4))[0]['skipped']=='tie'


@pytest.mark.parametrize('changes', [dict(methods=['unknown']),dict(methods=['dpo','grpo']),
    dict(methods=['grpo']*2),dict(methods=['dpo']),dict(lengths=[0]),dict(lengths=[1]*3+[65]),
    dict(rewards=[float('nan')]*4),dict(focus=4),dict(clip=1),dict(kl=-1),dict(expired=-1)])
def test_bad_probes(changes):
    with pytest.raises(ValidationError):
        Experiment(**{**trial(['grpo']).model_dump(),**changes})


def test_api_isolated_playground(client):
    response = client.post('/api/training/playground', json=trial(['grpo','ngu']).model_dump())
    assert response.status_code == 200, response.text[:500]
    assert response.json()[0]['advantages'] == [-.5,-.5,-.5,1.5]


def test_protocol_checks_context_size():
    assert comparison_key(dict(seq_len=512)) != comparison_key(dict(seq_len=4096))


def test_sequence_and_token_clipping_differ_on_opposing_shifts():
    token, sequence = simulate(trial(['grpo', 'gspo'], spread=.5))
    assert token['gradients'][-1][-1] == 0
    assert token['gradients'][-1][0] < 0
    assert len(set(sequence['gradients'][-1])) == 1
    assert sequence['gradients'][-1][-1] < 0


def test_parameter_is_validated_and_changes_real_gradient():
    default, = simulate(trial(['sapo'], delta=.7))
    override, = simulate(trial(['sapo'], delta=.7, parameters={'sapo':{'tau_positive':4}}))
    assert abs(override['gradients'][-1][0]) < abs(default['gradients'][-1][0])
    assert override['gradients'][0] == default['gradients'][0]
    for params in ({'sapo':{'tau_positive':0}}, {'sapo':{'bogus':1}}, {'grpo':{}}):
        with pytest.raises(ValidationError):
            trial(['sapo'], parameters=params)
