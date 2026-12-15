import json
from pathlib import Path
import time
import pytest
import torch
from safetensors.torch import load_file
from backend.routes import diffusion as route
from backend.services.diffusion.models import MaskedTextModel,masked_loss,sample_text
from backend.services.diffusion.data import text_rows,text_batch
from backend.services.diffusion.runtime import train,generate
from backend.services.diffusion.catalog import download_spec


def test_catalog_and_download_capabilities(client):
    models=client.get('/api/diffusion/catalog').json()['models']
    assert {row['kind'] for row in models}=={'image','text'}
    assert next(row for row in models if row['id']=='sdxl')['methods']==[]
    plan=download_spec('sd15')
    assert not any(pattern.endswith('.ckpt') or pattern.endswith('.bin') for pattern in plan['patterns'])
    assert len(plan['revision'])==40
    assert client.post('/api/diffusion/jobs',json={'model_id':'sdxl','operation':'train'}).status_code==422
    assert client.post('/api/diffusion/jobs',json={'model_id':'unknown'}).status_code==422


def test_text_masks_exclude_prompt_and_padding_and_backbone_is_bidirectional(tmp_path):
    torch.set_num_threads(2);torch.manual_seed(8)
    path=tmp_path/'text.jsonl';path.write_text(json.dumps({'prompt':'long prompt: ','response':'yes'})+'\n'+json.dumps({'text':'a'})+'\n')
    rows=text_rows(path,64);ids,eligible,attention=text_batch(rows,'cpu',259)
    assert not eligible[0,:rows[0][1]].any() and eligible[0,rows[0][1]:].all()
    assert not eligible[1,len(rows[1][0]):].any()
    model=MaskedTextModel().eval()
    a=torch.tensor([[256,65,66]]);b=a.clone();b[0,-1]=67
    assert not torch.allclose(model(a).logits[:,0],model(b).logits[:,0])
    loss=masked_loss(model,ids,eligible,attention,258);loss.backward()
    assert torch.isfinite(loss) and any(p.grad is not None and p.grad.abs().sum()>0 for p in model.parameters())
    result=sample_text(model,a[:,:1],8,4,258,forbidden=(256,259))
    assert result.shape==(1,8) and not (result==258).any()
    with pytest.raises(ValueError,match='no target'):text_rows(path,4)


@pytest.mark.parametrize('model_id',['native_ddpm','native_unet','native_mdlm','native_flow','native_rectified','native_consistency'])
def test_real_training_resume_and_export_generation(client,workspace,tmp_path,model_id):
    torch.set_num_threads(2)
    examples=client.post('/api/diffusion/examples').json()
    config=route.DiffusionRequest(model_id=model_id,operation='train',device='cpu',max_steps=2,save_every=1,batch_size=2,seq_len=64,image_size=16,
        dataset_path=examples['image_dataset' if model_id!='native_mdlm' else 'text_dataset']).model_dump()
    output=tmp_path/'out';config['output_dir']=str(output)
    train(config,tmp_path/'metrics.json')
    first=load_file(str(output/'final_model/model.safetensors'))
    continued={**config,'max_steps':4,'resume_from_checkpoint':str(output/'checkpoint-2'),'output_dir':str(tmp_path/'continued')}
    train(continued,tmp_path/'continued.json')
    uninterrupted={**config,'max_steps':4,'output_dir':str(tmp_path/'uninterrupted')}
    train(uninterrupted,tmp_path/'uninterrupted.json')
    resumed=load_file(str(tmp_path/'continued/final_model/model.safetensors'))
    baseline=load_file(str(tmp_path/'uninterrupted/final_model/model.safetensors'))
    assert all(torch.equal(resumed[name],baseline[name]) for name in baseline)
    assert any(not torch.equal(first[name],resumed[name]) for name in first)
    generated=generate({**config,'model_path':str(tmp_path/'continued/final_model'),'native_size':'small','prompt':'Color: ','sampling_steps':4,'max_new_tokens':8},tmp_path/'generated')
    if model_id!='native_mdlm':
        from PIL import Image
        assert Image.open(generated['image_path']).size==(16,16)
    else:assert len(generated['tokens'])==8 and 258 not in generated['tokens']


def test_owned_worker_via_api_and_artifact(client,workspace):
    examples=client.post('/api/diffusion/examples').json()
    payload=dict(model_id='native_ddpm',operation='train',device='cpu',max_steps=2,save_every=1,image_size=16,dataset_path=examples['image_dataset'])
    preflight=client.post('/api/diffusion/preflight',json=payload)
    assert preflight.status_code==200 and preflight.json()['ready'],preflight.text
    response=client.post('/api/diffusion/jobs',json=payload)
    assert response.status_code==200,response.text
    run_id=response.json()['run_id']
    deadline=time.monotonic()+30
    while time.monotonic()<deadline:
        job=client.get(f'/api/diffusion/jobs/{run_id}').json()
        if job['metrics']['status'] in ('completed','error') and not job['running']:break
        time.sleep(.1)
    assert job['metrics']['status']=='completed',job
    assert job['checkpoints'] and job['result']['export_path']
    assert client.post('/api/diffusion/jobs/missing/stop').status_code==404


def test_preflight_blocks_missing_data_and_custom_code_and_low_memory(client,workspace,monkeypatch):
    result=client.post('/api/diffusion/preflight',json={'model_id':'native_mdlm','operation':'train','dataset_path':'missing','device':'cpu'}).json()
    assert not result['ready']
    with pytest.raises(ValueError):route.DiffusionRequest(learning_rate=float('nan'))
    monkeypatch.setattr('psutil.virtual_memory',lambda:type('Mem',(),{'available':1000})())
    report=route.resources(route.DiffusionRequest(operation='train',device='cpu').model_dump())
    assert report['blocked'] and report['reasons']


def test_exports_are_marked_for_the_diffusion_workspace(tmp_path):
    from backend.routes.models import _detect_architecture
    (tmp_path/'diffusion.json').write_text(json.dumps({'model_id':'native_mdlm'}))
    assert _detect_architecture(tmp_path)=='diffusion_native_mdlm'
    (tmp_path/'diffusion.json').write_text('broken')
    assert _detect_architecture(tmp_path)=='diffusion'


def test_preflight_rejects_empty_or_incomplete_exports_without_launching(client,workspace):
    folder=workspace/'broken';folder.mkdir()
    (folder/'diffusion.json').write_text(json.dumps({'model_id':'native_ddpm'}))
    result=client.post('/api/diffusion/preflight',json={'model_id':'native_ddpm','model_path':str(folder),'device':'cpu'}).json()
    assert not result['ready'] and 'complete trained native export' in str(result['checks'])
    assert not list((workspace/'.runs').glob('diffusion_*'))


def test_nano_and_small_architectures_and_authoritative_export_budget(tmp_path):
    from backend.services.diffusion.models import create_native,native_parameters,schedule
    for model_id in ['native_ddpm','native_unet','native_mdlm']:
        counts=[]
        for size in ['nano','tiny','small']:
            config={'model_id':model_id,'native_size':size}
            model=create_native(config)
            counts.append(sum(p.numel() for p in model.parameters()))
            assert native_parameters(config)==counts[-1]
        assert counts[0]<counts[1]<counts[2]
    beta,alpha=schedule('cpu','cosine')
    assert (beta>0).all() and (beta<1).all() and (alpha[1:]<alpha[:-1]).all()
    (tmp_path/'diffusion.json').write_text(json.dumps({'model_id':'native_unet','config':{'native_size':'nano','image_size':32}}))
    (tmp_path/'model.safetensors').write_bytes(b'budget fixture only')
    config=route.DiffusionRequest(model_id='native_unet',native_size='small',model_path=str(tmp_path),device='cpu').model_dump()
    report=route.resources(config)
    assert report['parameters']==native_parameters({'model_id':'native_unet','native_size':'nano'})


def test_text_generation_stops_display_at_eos_and_keeps_raw_tokens(tmp_path,monkeypatch):
    from backend.services.diffusion.models import create_native
    from safetensors.torch import save_model
    c=route.DiffusionRequest(model_id='native_mdlm',native_size='nano',model_path=str(tmp_path),device='cpu',prompt='Color: ',max_new_tokens=5).model_dump()
    save_model(create_native(c),str(tmp_path/'model.safetensors'))
    (tmp_path/'diffusion.json').write_text(json.dumps({'model_id':'native_mdlm','config':c}))
    monkeypatch.setattr('backend.services.diffusion.runtime.sample_text',lambda *a,**k:torch.tensor([[114,101,100,257,88]]))
    result=generate(c,tmp_path/'result')
    assert result['text']=='red' and result['tokens']==[114,101,100,257,88]


@pytest.mark.parametrize('model_id',['native_ddpm','native_unet','native_mdlm','native_flow','native_rectified','native_consistency'])
def test_held_out_evaluation_is_repeatable_and_does_not_change_training(tmp_path,model_id):
    from PIL import Image
    from backend.services.diffusion.runtime import evaluate_native,validation_data
    from backend.services.diffusion.models import create_native
    from backend.services.diffusion.data import image_rows
    torch.set_num_threads(2)
    if model_id=='native_mdlm':
        training=tmp_path/'train.txt';training.write_text('training sentence\nanother training example\n')
        validation=tmp_path/'validation.txt';validation.write_text('unseen validation\na separate sentence\n')
    else:
        training=tmp_path/'train';training.mkdir();validation=tmp_path/'validation';validation.mkdir()
        for folder,colors in [(training,['red','green']),(validation,['blue','yellow'])]:
            for index,color in enumerate(colors):Image.new('RGB',(16,16),color).save(folder/f'{index}.png')
    c=route.DiffusionRequest(model_id=model_id,native_size='nano',operation='train',device='cpu',dataset_path=str(training),validation_path=str(validation),eval_every=1,max_steps=4,save_every=2,image_size=16,seq_len=64,max_new_tokens=8,batch_size=2).model_dump()
    c['output_dir']=str(tmp_path/'evaluated')
    result=train(c,tmp_path/'metrics.json')
    assert [point['step'] for point in result['validation_history']]==[1,2,3,4]
    metrics=json.loads((tmp_path/'metrics.json').read_text())
    expected = {'native_flow':'velocity_mse','native_rectified':'velocity_mse','native_consistency':'consistency_pseudo_huber','native_mdlm':'fully_masked_token_ce'}
    assert metrics['validation_examples']==2 and metrics['validation_metric']==expected.get(model_id,'fixed_noise_mse')
    baseline={**c,'validation_path':'','output_dir':str(tmp_path/'baseline')}
    train(baseline,tmp_path/'baseline.json')
    resumed={**c,'resume_from_checkpoint':str(tmp_path/'evaluated/checkpoint-2'),'output_dir':str(tmp_path/'resumed')}
    resumed_result=train(resumed,tmp_path/'resumed.json')
    weights=[load_file(str(tmp_path/name/'final_model/model.safetensors')) for name in ['evaluated','baseline','resumed']]
    assert all(torch.equal(weights[0][key],other[key]) for other in weights[1:] for key in weights[0])
    assert resumed_result['validation_history']==result['validation_history']
    rows=text_rows(training,64) if model_id=='native_mdlm' else image_rows(training,16)
    held_out,_=validation_data(c,rows);model=create_native(c).train()
    rng=torch.get_rng_state().clone()
    first=evaluate_native(model,held_out,c,torch.device('cpu'))
    assert evaluate_native(model,held_out,c,torch.device('cpu'))==first
    assert model.training and torch.equal(rng,torch.get_rng_state())
    # A validation file changed in place must not silently rewrite an existing experiment.
    if model_id=='native_mdlm':validation.write_text('changed held-out example\n')
    else:Image.new('RGB',(16,16),'purple').save(validation/'0.png')
    with pytest.raises(ValueError,match='validation dataset changed'):
        train({**resumed,'output_dir':str(tmp_path/'invalid')},tmp_path/'invalid.json')


def test_validation_rejects_content_overlap_and_unsupported_models(tmp_path):
    from PIL import Image
    from backend.services.diffusion.runtime import validation_data
    from backend.services.diffusion.data import image_rows
    a=tmp_path/'train.txt';a.write_text('same content\n')
    b=tmp_path/'validation.txt';b.write_text('same content\n')
    c=route.DiffusionRequest(model_id='native_mdlm',validation_path=str(b),seq_len=64).model_dump()
    with pytest.raises(ValueError,match='overlaps'):validation_data(c,text_rows(a,64))
    train_dir=tmp_path/'train';train_dir.mkdir();test_dir=tmp_path/'test';test_dir.mkdir()
    Image.new('RGB',(16,16),'red').save(train_dir/'a.png')
    (test_dir/'renamed.png').write_bytes((train_dir/'a.png').read_bytes())
    c.update(model_id='native_unet',validation_path=str(test_dir))
    with pytest.raises(ValueError,match='overlaps'):validation_data(c,image_rows(train_dir,16))
    with pytest.raises(ValueError,match='native models only'):
        route.DiffusionRequest(model_id='sd15',operation='train',validation_path=str(b))


def test_local_lora_filename_selection_is_offline_and_unambiguous(tmp_path):
    from backend.services.diffusion.runtime import local_lora_weight_name
    with pytest.raises(ValueError,match='safetensors'):local_lora_weight_name(tmp_path)
    (tmp_path/'custom.safetensors').write_bytes(b'fixture')
    assert local_lora_weight_name(tmp_path)=='custom.safetensors'
    (tmp_path/'second.safetensors').write_bytes(b'fixture')
    with pytest.raises(ValueError,match='Multiple'):local_lora_weight_name(tmp_path)
    (tmp_path/'pytorch_lora_weights.safetensors').write_bytes(b'fixture')
    assert local_lora_weight_name(tmp_path)=='pytorch_lora_weights.safetensors'


@pytest.mark.parametrize('method',['native_flow','native_rectified'])
def test_velocity_is_path_derivative(method):
    from backend.services.diffusion.transport import path_and_velocity
    x = torch.randn(3,3,4,4,dtype=torch.double)
    noise = torch.randn_like(x)
    t = torch.tensor([0., .4, 1.],dtype=torch.double)
    position,velocity = path_and_velocity(method,x,noise,t)
    torch.testing.assert_close(position[0],noise[0])
    torch.testing.assert_close(position[-1],x[-1])
    right,_ = path_and_velocity(method,x,noise,t+1e-5)
    left,_ = path_and_velocity(method,x,noise,t-1e-5)
    torch.testing.assert_close(velocity,(right-left)/2e-5)


def test_consistency_boundary_and_stop_gradient():
    from backend.services.diffusion.transport import loss,denoise,SIGMA_MIN,sample
    calls=[]
    class Probe(torch.nn.Module):
        def forward(self,x,t):
            calls.append(torch.is_grad_enabled())
            return torch.ones_like(x)*self.w
    model=Probe()
    model.w=torch.nn.Parameter(torch.tensor(.5))
    x=torch.randn(2,3,16,16)
    torch.testing.assert_close(denoise(model,x,torch.full((2,),SIGMA_MIN)),x,atol=0,rtol=0)
    calls.clear()
    loss('native_consistency',model,x).backward()
    assert calls==[False,True] and torch.isfinite(model.w.grad) and model.w.grad!=0
    for steps in (1,4):
        calls.clear()
        images=sample('native_consistency',model,16,steps,'cpu',torch.Generator().manual_seed(7))
        assert len(calls)==steps and images.abs().max()<=1


@pytest.mark.parametrize('method', ['native_flow', 'native_rectified', 'native_consistency',
                                    'native_ddpm', 'native_unet', 'native_mdlm'])
def test_native_diffusion_notebook(client, method):
    data = client.post('/api/diffusion/examples').json()
    dataset = data['text_dataset' if method == 'native_mdlm' else 'image_dataset']
    config = dict(model_id=method, operation='train', device='cpu', dataset_path=dataset)
    response = client.post('/api/training/notebook/diffusion', json=config)
    assert response.status_code == 200, response.text[:300]
    nb = response.json()
    assert nb['nbformat'] == 4
    meta = nb['metadata']['studio']
    assert meta['objective'] == method
    assert 'backend/services/diffusion/transport.py' in meta['sha256']


def test_diffusion_notebook_rejects_unsupported_runs(client):
    dataset = client.post('/api/diffusion/examples').json()['image_dataset']
    config = dict(model_id='native_flow', operation='train', device='cpu', dataset_path=dataset)
    for patch in [dict(model_id='sd15'), dict(operation='generate'), dict(image_size=256), dict(dataset_path='')]:
        assert client.post('/api/training/notebook/diffusion', json=config | patch).status_code == 400
