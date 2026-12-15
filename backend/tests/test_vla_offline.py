import json
from pathlib import Path
import math
import pytest
import torch
from PIL import Image
from safetensors.torch import load_file

from backend.routes.vla import VLATrainingRequest, normalized
from backend.services.vla_data import Demonstrations
from backend.services.vla_training import train
from backend.services.vla_offline import expectile, conservative_gap


class Metrics:
    def __init__(self):
        self.metrics = {}

    def update(self, **items):
        self.metrics.update(items)

    def log_step(self,*args):
        pass

    def log_checkpoint(self,*args,**kw):
        pass


def examples(root,method='iql',action_type='discrete'):
    data = root/'demo.jsonl'
    Image.new('RGB',(16,16),'blue').save(root/'obs.png')
    samples = [dict(instruction='pick',image='obs.png',state=[i],actions=[i] if action_type=='discrete' else [[i,1-i]],
                    reward=i,done=bool(i),next_image='obs.png',next_state=[1]) for i in range(2)]
    data.write_text(''.join(json.dumps(s)+'\n' for s in samples))
    return normalized(VLATrainingRequest(dataset_path=str(data),offline_method=method,action_type=action_type,
        action_dim=2,state_dim=1,action_horizon=1,max_steps=3,batch_size=2,gradient_accumulation=2,
        save_every=2,device='cpu',image_size=16,hidden_dim=16,output_dir=str(root/'out')))


@pytest.mark.parametrize('method,kind',[('iql','continuous'),('iql','discrete'),('awac','discrete'),('cql','discrete')])
def test_offline_updates_and_replay(tmp_path,method,kind):
    c = examples(tmp_path,method,kind)
    m = Metrics()
    train(c,m)
    assert m.metrics['status']=='completed'
    for k in ['actor_loss','critic_loss','offline_diagnostic']:
        assert math.isfinite(m.metrics[k])
    checkpoint = tmp_path/'out/checkpoint-2'
    train(dict(c,resume_from_checkpoint=str(checkpoint),output_dir=str(tmp_path/'resume')),Metrics())
    before = load_file(checkpoint/'policy.safetensors')
    final = load_file(tmp_path/'out/final_model/policy.safetensors')
    resumed = load_file(tmp_path/'resume/final_model/policy.safetensors')
    assert any(not torch.equal(before[k],final[k]) for k in final)
    assert all(torch.equal(final[k],resumed[k]) for k in final)


def test_values():
    assert expectile(torch.tensor([-1.,2.]),.75).item()==pytest.approx(1.625)
    assert conservative_gap(torch.zeros(2,3),torch.tensor([0,2])).item()==pytest.approx(math.log(3))


@pytest.mark.parametrize('key',['reward','done','next_image','next_state'])
def test_requires_transition(tmp_path,key):
    c=examples(tmp_path)
    path=Path(c['dataset_path'])
    first=json.loads(path.read_text().splitlines()[0])
    del first[key]
    path.write_text(json.dumps(first))
    with pytest.raises(ValueError,match=key):
        Demonstrations(path,c)


def test_notebook_includes_critic(tmp_path):
    from backend.services.pipeline_notebook import build
    c=examples(tmp_path)
    notebook=build('vla',c)
    assert 'class OfflineControl' in str(notebook) and '2110.06169' in str(notebook)
