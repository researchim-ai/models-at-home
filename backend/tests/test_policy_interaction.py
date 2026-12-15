from types import SimpleNamespace

import pytest
import torch

from backend.services.datasets.text import load_records
from backend.services.posttraining import REGISTRY
from backend.services.trainers.interaction import interact, lookup_table
from backend.services.trainers.policy import native_config
from backend.services.trainers.update import PolicyUpdate


class Policy(torch.nn.Module):
    generation_config = SimpleNamespace(eos_token_id=2)

    def __init__(self):
        super().__init__()
        self.head = torch.nn.Embedding(8, 8)

    def generate(self, input_ids, **kwargs):
        assert input_ids.tolist() == [[1, 3, 2, 4, 5]]
        assert kwargs['max_new_tokens'] == 4
        assert kwargs['attention_mask'].tolist() == [[1] * 5]
        return torch.cat((input_ids, torch.tensor([[6, 2]])), 1)

    def forward(self, input_ids, **kwargs):
        return SimpleNamespace(logits=self.head(input_ids))


class Tokenizer:
    pad_token_id = 0

    def decode(self, tokens, **kwargs):
        return {3: 'LOOKUP sku42', 6: 'blue', 7: 'wrong'}[tokens[0].item()]

    def encode(self, text, **kwargs):
        assert text == '\nObservation: blue\nAssistant: '
        return [4, 5]


@pytest.mark.parametrize('name', ['grpo', 'ngu'])
def test_lookup_gradients_and_accounting(tmp_path, name):
    path = tmp_path / 'tasks.jsonl'
    path.write_text('{"prompt":"color?","lookup":{"sku42":"blue"},"answer":"blue"}')
    example = load_records(path)[0]
    trainer = PolicyUpdate()
    trainer.config = dict(mixed_precision='no', policy_turns=2, grpo_algorithm=name,
                          grpo_group_size=2, grpo_max_new_tokens=8, grpo_temperature=1.,
                          grpo_clip_eps_low=.2, grpo_clip_eps_high=.2, grpo_kl_weight=0.)
    trainer.rl = native_config(trainer.config)
    trainer.objective = REGISTRY[name]
    trainer.model, trainer.tokenizer, trainer.torch = Policy(), Tokenizer(), torch
    inputs = dict(input_ids=torch.tensor([[1]]), attention_mask=torch.tensor([[1]]))
    actions = [torch.tensor([3, 2]), torch.tensor([7, 2])]
    texts, trainer.turn_masks, lengths, calls = interact(trainer, inputs, actions, example, None)
    assert texts == ['blue', 'wrong']
    assert lengths == [4, 2]
    assert calls == [[dict(key='sku42', found=True)], []]
    scores = torch.tensor([1., 0.])
    item = trainer._score_group(inputs, actions, texts, scores, torch.tensor([1., -1.]), 'task')[0]
    assert item.action_mask.tolist() == [1, 1, 0, 0, 1, 1]
    assert item.sequences.tolist() == [1, 3, 2, 4, 5, 6, 2]
    item.action_mask = item.action_mask[None]
    item.action_log_probs = item.action_log_probs.detach()[None]
    item.advantages = item.advantages[None]
    logits = item.action_log_probs.clone().requires_grad_()
    loss, _ = trainer.objective.loss(None, trainer.rl)(logits, item)
    loss.backward()
    assert logits.grad.ne(0).tolist() == item.action_mask.bool().tolist()
    trainer.config['policy_token_budget'] = 8
    texts, _, lengths, calls = interact(trainer, inputs, [torch.tensor([3, 2])], example, None)
    assert (texts, lengths, calls) == ([''], [2], [[]])


@pytest.mark.parametrize('table', [None, {}, {'a b': 'x'}, {'a': 1}, {'a': 'x'*1025}])
def test_bad_tables(table):
    with pytest.raises(ValueError):
        lookup_table({'metadata': {'lookup': table}})


def test_bounded_observations():
    from backend.services.trainers.interaction import observe
    assert lookup_table({'metadata': {'policy_tools':['CALC']}}) == {}
    assert observe('CALC', '0.1 + 0.2', {})[0] == '0.3'
    for invalid in ['10/0','1**2','1e309+1','1+2+3','foo()','9'*100]:
        assert not observe('CALC',invalid,{})[1]['found']
    table = {str(i): 'Blue pen' for i in range(12)}
    value, trace = observe('SEARCH','BLUE',table)
    assert value == '0, 1, 2, 3, 4' and trace['count'] == 12
    with pytest.raises(ValueError):
        lookup_table({'metadata': {'policy_tools':['unknown']}})


def test_calculator_trajectory_mask():
    class CalcTokenizer(Tokenizer):
        def decode(self, tokens, **kwargs):
            return 'CALC 2 * 4' if tokens[0].item() == 3 else '8'

        def encode(self, text, **kwargs):
            assert text == '\nObservation: 8\nAssistant: '
            return [4,5]

    trainer = SimpleNamespace(torch=torch, tokenizer=CalcTokenizer(), model=Policy(),
                              config={'policy_turns':2}, _generation_limit=lambda:8)
    inputs = dict(input_ids=torch.tensor([[1]]), attention_mask=torch.tensor([[1]]))
    texts, masks, lengths, calls = interact(trainer, inputs, [torch.tensor([3,2])],
                                          {'metadata':{'policy_tools':['CALC']}}, True)
    assert texts == ['8'] and lengths == [4] and calls[0][0]['found']
    assert masks[0].tolist() == [1,1,0,0,1,1]


def test_long_episode_and_terminal_boundary():
    from backend.services.trainers.interaction import step_environment, validate_environment
    states = {str(i):dict(observation=str(i),actions={'go':str(i+1)} if i<20 else {}) for i in range(21)}
    graph = dict(start='0',goal='20',states=states)
    with pytest.raises(ValueError,match='unreachable'):
        validate_environment(dict(environment=graph),20)
    validate_environment(dict(environment=graph),21)
    s = '0'
    assert step_environment(graph,s,'unknown')[0]=='0'
    for i in range(20):
        s, obs, call = step_environment(graph,s,'go')
        assert obs == str(i+1) and call['goal']==(i==19)
    assert graph['start']=='0'


def test_independent_act_rollouts_and_mask():
    class TaskTokenizer(Tokenizer):
        def decode(self, tokens, **kwargs):
            return {3:'ACT open',6:'blue',7:'blue'}[tokens[0].item()]

    trainer = SimpleNamespace(torch=torch, tokenizer=TaskTokenizer(), model=Policy(),
                              config={'policy_turns':2}, _generation_limit=lambda:8)
    inputs = dict(input_ids=torch.tensor([[1]]), attention_mask=torch.tensor([[1]]))
    env = dict(start='box',goal='inside',states={
        'box':dict(observation='closed',actions=dict(open='inside')),
        'inside':dict(observation='blue')})
    texts, masks, lengths, traces = interact(trainer,inputs,[torch.tensor([3,2]),torch.tensor([7,2])],
        dict(metadata=dict(policy_tools=['ACT'],environment=env)),True)
    assert texts==['blue','blue'] and traces[0][0]['goal'] and not traces[1]
    assert masks[0].tolist()==[1,1,0,0,1,1] and lengths==[4,2]


def test_act_goal_gates_correct_guesses():
    from contextlib import nullcontext
    from backend.services.llm_native_trainer import NativeLLMTrainer

    class Actor(Policy):
        def generate(self,input_ids,**kwargs):
            if input_ids.size(1)==1:
                return torch.tensor([[1,self.action,2]])
            return super().generate(input_ids,**kwargs)

    class TaskTokenizer(Tokenizer):
        def decode(self,tokens,**kwargs):
            return {3:'ACT open',6:'blue',7:'blue'}[tokens[0].item()]

    actor=Actor()
    actor.device='cpu'
    seen=[]
    def encode(messages):
        seen.append(messages[-1]['content'])
        return dict(input_ids=torch.tensor([[1]]),attention_mask=torch.tensor([[1]]))
    trainer=SimpleNamespace(config=dict(training_backend='models-at-home',policy_turns=2),
        model=actor,tokenizer=TaskTokenizer(),torch=torch,_encode=encode,_amp=nullcontext,
        _generation_limit=lambda:8,_sampling_options=lambda _: {},
        reward=SimpleNamespace(batch_call=lambda texts,*a,**kw:torch.tensor([float(texts==['blue'])])))
    graph=dict(start='box',goal='inside',states={
        'box':dict(observation='closed',actions=dict(open='inside')),
        'inside':dict(observation='blue')})
    example=dict(messages=[dict(role='user',content='color?')],answer='blue',
                 metadata=dict(policy_tools=['ACT'],environment=graph))
    actor.action=7
    assert NativeLLMTrainer._collect(trainer,validation=example)[0]==0.
    actor.action=3
    assert NativeLLMTrainer._collect(trainer,validation=example)[0]==1.
    assert seen==['color?\nObservation: closed']*2
