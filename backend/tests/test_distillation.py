import json
import time

import pytest
import torch

from backend.services.distillation.config import Settings, prepare
from backend.services.distillation.objectives import objective, METHODS
from backend.services.distillation.worker import run


@pytest.fixture
def pair(workspace):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
    torch.manual_seed(7)
    for name, width in [('student',16),('teacher',32)]:
        path = workspace/name
        raw = Tokenizer(models.WordLevel({'<unk>':0,'<end>':1,'Hello':2,'world':3,'!':4},unk_token='<unk>'))
        raw.pre_tokenizer = pre_tokenizers.Whitespace()
        tok = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token='<unk>', eos_token='<end>')
        tok.save_pretrained(path)
        GPT2LMHeadModel(GPT2Config(vocab_size=8,n_positions=32,n_embd=width,n_layer=1,n_head=2,
                                   bos_token_id=1,eos_token_id=1)).save_pretrained(path)
    data = workspace/'train.jsonl'
    data.write_text('{"prompt":"Hello","response":"world !"}\n')
    return dict(student=str(workspace/'student'),teacher=str(workspace/'teacher'),dataset=str(data),
                tuning='full',device='cpu',max_steps=2,context=16,max_new_tokens=3,method='logit_kd')


def test_distillation_gradients():
    p = torch.tensor([[.8,.2],[.4,.6]]).log().requires_grad_()
    q = torch.tensor([[.3,.7],[.7,.3]]).log().requires_grad_()
    tokens = torch.tensor([1,0])
    for method in METHODS:
        loss, _, _ = objective(method,q,p,tokens,2.,.2)
        if method=='minillm':
            short = torch.distributions.kl_divergence(torch.distributions.Categorical(logits=q),
                                                       torch.distributions.Categorical(logits=p.detach()))
            expected = ((short[0]-q.log_softmax(1)[0,1]*torch.log(torch.tensor(.4/.7)))*.7/.6 +
                        short[1]*.7/.64)/2
        else:
            t = 2 if method=='logit_kd' else 1
            expected = torch.nn.functional.kl_div((q/t).log_softmax(-1),(p.detach()/t).softmax(-1),
                                                  reduction='batchmean')*t*t
        torch.testing.assert_close(loss, expected)
        torch.testing.assert_close(torch.autograd.grad(loss,q)[0],torch.autograd.grad(expected,q)[0])
        assert p.grad is None


@pytest.mark.parametrize('method', METHODS)
def test_updates_student_only(pair, workspace, method, monkeypatch):
    from transformers import AutoModelForCausalLM
    load = AutoModelForCausalLM.from_pretrained
    models = []
    def track(*args, **kwargs):
        model = load(*args, **kwargs)
        models.append((model,[p.detach().clone() for p in model.parameters()]))
        return model
    monkeypatch.setattr(AutoModelForCausalLM,'from_pretrained',track)
    stats = run(Settings(**dict(pair,method=method)), workspace, workspace/'metrics.json')
    assert stats['step']==2 and stats['grad_norm']>0
    (teacher, before), (student, initial) = models
    assert all(not p.requires_grad and p.grad is None and torch.equal(p,v) for p,v in zip(teacher.parameters(),before))
    assert any(not torch.equal(p,v) for p,v in zip(student.parameters(),initial))
    saved = load(workspace/'final_model')
    assert all(torch.equal(p,v) for p,v in zip(saved.parameters(),student.parameters()))


def test_rejects_mismatched_ids_and_bad_rows(pair,workspace):
    (workspace/'train.jsonl').write_text('{"prompt":"Hello"}\n')
    with pytest.raises(ValueError,match='response'):
        prepare(Settings(**pair))
    c = Settings(**dict(pair,method='on_policy'))
    assert prepare(c)[1]==[([2],[])]
    path = workspace/'teacher/tokenizer.json'
    data = json.loads(path.read_text())
    data['model']['vocab'].update(Hello=3,world=2)
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='Incompatible'):
        prepare(c)


def test_api_worker_and_export(client, pair, workspace):
    url = '/api/training/distillation/'
    assert {r['id'] for r in client.get(url+'methods').json()} == set(METHODS)
    assert client.post(url+'start',json=dict(pair,method='invalid')).status_code==422
    checked = client.post(url+'check',json=pair)
    assert checked.status_code==200,checked.text
    assert checked.json()['rows']==1
    for method in METHODS:
        result = client.post('/api/training/notebook/distillation',json=dict(pair,method=method))
        assert result.status_code==200,result.text[:500]
        assert result.json()['metadata']['studio']['objective']==method
    response = client.post(url+'start',json=pair)
    assert response.status_code==200,response.text
    uid = response.json()['run_id']
    for _ in range(300):
        run_data = client.get('/api/training/runs/'+uid).json()
        if run_data['status'] in ('completed','error'):
            break
        time.sleep(.2)
    assert run_data['status']=='completed',(workspace/'.runs'/uid/'stderr.log').read_text()[-1500:]
    assert len(client.get('/api/training/runs/'+uid+'/metrics').json()['history'])==2
