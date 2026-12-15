"""Numerical checks using local tiny models without downloads."""
import math

import pytest
import torch

from backend.services.peft_methods import METHODS, adapter_config, attach_allocator, groups, normalize


def config(variant, **options):
    c = dict(stage='sft',tuning_method='lora',peft_variant=variant,learning_rate=.002,
             lora_r=4,loraplus_ratio=8.,adalora_target_r=2,max_steps=8)
    c.update(options)
    normalize(c)
    return c


def test_catalog_and_legacy_request(client):
    rows = client.get('/api/training/adapters').json()
    assert {row['id'] for row in rows}==set(METHODS)
    assert all(row['ru']['use'] and row['en']['use'] and row['paper'] for row in rows)
    assert not {'peft_variant','loraplus_ratio','adalora_target_r'}.intersection(config('lora'))


@pytest.mark.parametrize('variant,params',[
    ('bad',{}),('dora',dict(tuning_method='full')),('adalora',dict(max_steps=0)),
    ('adalora',dict(stage='grpo')),('adalora',dict(adalora_target_r=4)),
    ('adalora',dict(resume_from_checkpoint='/tmp/model')),('loraplus',dict(optimizer='muon')),
    ('dora',dict(training_backend='unsloth')),('rslora',dict(policy_rollout_gpu=1)),
    ('dora',dict(tuning_method='qlora')),('rslora',dict(stage='pretrain')),
])
def test_reject_unsupported(variant,params):
    with pytest.raises(ValueError):
        config(variant,**params)


@pytest.mark.parametrize('variant',METHODS)
def test_step_schedule_and_saved_logits(tmp_path,variant):
    from peft import get_peft_model,PeftModel
    from transformers import LlamaConfig,LlamaForCausalLM
    from types import SimpleNamespace
    torch.manual_seed(32)
    c = config(variant)
    base = LlamaForCausalLM(LlamaConfig(vocab_size=32,hidden_size=16,intermediate_size=32,
                                       num_attention_heads=2,num_key_value_heads=2,num_hidden_layers=2))
    base.save_pretrained(tmp_path/'base')
    ids = torch.tensor([[2,4,8,2,5,1]])
    with torch.no_grad():
        before = base.eval()(ids).logits
    model = get_peft_model(base,adapter_config(c,base,r=4,lora_alpha=8,lora_dropout=0.,
                                              target_modules=['q_proj','v_proj'],task_type='CAUSAL_LM'))
    layer = model.base_model.model.model.layers[0].self_attn.q_proj
    if variant!='adalora':
        assert layer.scaling['default']==pytest.approx(8/(math.sqrt(4) if variant=='rslora' else 4))
        assert layer.use_dora['default']==(variant=='dora')
    opt = torch.optim.AdamW(groups(model,c),lr=c['learning_rate'])
    stats = {}
    attach_allocator(opt,model,c,SimpleNamespace(update=stats.update))
    sched = torch.optim.lr_scheduler.ExponentialLR(opt,gamma=.97)
    model.train()
    for _ in range(c['max_steps']):
        opt.zero_grad()
        for _ in range(2):
            (model(input_ids=ids,labels=ids).loss/2).backward()
        opt.step()
        sched.step()
        if variant=='loraplus':
            a,b = opt.param_groups
            assert b['lr']==pytest.approx(a['lr']*8)
            assert {id(p) for p in b['params']}=={id(p) for n,p in model.named_parameters() if '.lora_B.' in n}
    if variant=='adalora':
        assert stats==dict(adalora_step=8,adalora_active_rank=2.)
    expected = model.eval()(ids).logits.detach()
    assert not torch.equal(before,expected)
    model.save_pretrained(tmp_path/'export')
    restored = PeftModel.from_pretrained(LlamaForCausalLM.from_pretrained(tmp_path/'base'),tmp_path/'export')
    if variant=='adalora':
        ranks = [m.lora_E['default'].shape[0] for m in restored.modules() if hasattr(m,'lora_E')]
        assert sum(ranks)==8 and len(ranks)==4
    torch.testing.assert_close(restored.eval()(ids).logits,expected,rtol=1e-5,atol=1e-6)


@pytest.mark.parametrize('kind,stage',[('llm','sft'),('vlm','vlm_sft')])
@pytest.mark.parametrize('variant',['dora','rslora','loraplus','adalora'])
def test_notebook_carries_selected_adapter(client,workspace,kind,stage,variant):
    data = workspace/'examples.jsonl'
    data.write_text('{"prompt":"color?","answer":"red"}\n')
    model = workspace/'local-model'
    model.mkdir()
    (model/'config.json').write_text('{"model_type":"llama","max_position_embeddings":4096}')
    cfg = dict(stage=stage,model_path=str(model),dataset_path=str(data),tuning_method='lora',
               max_steps=12,peft_variant=variant,lora_r=8,adalora_target_r=3,loraplus_ratio=12)
    response = client.post('/api/training/notebook/'+kind,json=cfg)
    assert response.status_code==200,response.text[:500]
    nb = response.json()
    assert METHODS[variant][0] in nb['metadata']['studio']['title']
    assert any('%%studio_source backend/services/peft_methods.py' in cell['source'] and
               not cell['metadata'].get('jupyter',{}).get('source_hidden') for cell in nb['cells'])
    settings = next(cell['source'] for cell in nb['cells'] if cell['source'].startswith('config = '))
    assert "'peft_variant': '"+variant+"'" in settings
    if kind=='llm' and variant in ('dora','adalora'):
        assert "'merge_lora': False" in settings
