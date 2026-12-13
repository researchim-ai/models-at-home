"""Offline CPU integration: real local policy rollouts, native GRPO update and export.

No pretrained downloads or mocked model forwards. This tests mechanics, not quality.
"""
import json
import os
from pathlib import Path
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    with tempfile.TemporaryDirectory(prefix='mah-llm-grpo-') as temporary:
        os.environ.update(MODELS_AT_HOME_ROOT=temporary, CUDA_VISIBLE_DEVICES='',
                          ACCELERATE_USE_CPU='true', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                          OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
        import torch
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast, GPT2Config, GPT2LMHeadModel
        from fastapi.testclient import TestClient
        from backend.api import app
        from backend.services import processes
        torch.manual_seed(42)
        root=Path(temporary)
        tokens=['[UNK]','[PAD]','[EOS]','red','blue','green','color','answer','?']
        raw=Tokenizer(models.WordLevel({word:i for i,word in enumerate(tokens)},unk_token='[UNK]'))
        raw.pre_tokenizer=pre_tokenizers.Whitespace()
        tokenizer=PreTrainedTokenizerFast(tokenizer_object=raw,unk_token='[UNK]',pad_token='[PAD]',eos_token='[EOS]')
        tokenizer.chat_template="{% for message in messages %}{{ message['content'] + ' ' }}{% endfor %}"
        base=root/'base'
        tokenizer.save_pretrained(base)
        model=GPT2LMHeadModel(GPT2Config(vocab_size=len(tokens),n_positions=512,n_embd=32,n_layer=1,n_head=4,
            eos_token_id=2,pad_token_id=1,bos_token_id=2,attn_pdrop=0.,embd_pdrop=0.,resid_pdrop=0.))
        before={k:v.detach().clone() for k,v in model.state_dict().items()}
        model.save_pretrained(base)
        data=root/'data.jsonl'
        data.write_text((json.dumps({'prompt':'color ?', 'answer':'red'})+'\n')*4)
        settings=dict(stage='grpo',model_path=str(base),dataset_path=str(data),mixed_precision='no',
            max_steps=2,warmup_steps=0,learning_rate=1e-3,gradient_accumulation=1,
            grpo_prompt_batch_size=1,grpo_train_batch_size=2,grpo_group_size=8,grpo_max_new_tokens=4,
            grpo_max_prompts=2,grpo_kl_weight=0.,use_liger=False,liger_fused_ce=False,
            use_flash_attention=False,grad_checkpoint=False,save_every=1,log_every=1,
            grpo_reward_fn='custom',grpo_reward_rules=[{'conditions':[{'type':'contains','value':'red'}]}])
        client=TestClient(app)
        try:
            response=client.post('/api/training/start',json=settings)
            assert response.status_code==200,response.text
            identifier=response.json()['run_id']; run=root/'.runs'/identifier
            deadline=time.monotonic()+180
            while time.monotonic()<deadline:
                result=client.get(f'/api/training/runs/{identifier}').json()
                if result['status']=='error':
                    raise AssertionError((run/'stderr.log').read_text()[-8000:])
                if not processes.is_running(run):
                    assert result['status']=='completed',result
                    break
                time.sleep(.2)
            else: raise AssertionError('GRPO exceeded 180 seconds')
            assert result['current_step']==2, result
            monitored=client.get(f'/api/training/runs/{identifier}/metrics').json()
            assert monitored['history'] and monitored['metrics']['grad_norm']>0, monitored
            output=Path(result['config']['output_dir'])/'final_model'
            after=GPT2LMHeadModel.from_pretrained(output)
            delta=sum((v-before[k]).abs().sum().item() for k,v in after.state_dict().items())
            assert delta>0,'Policy weights did not change'
            rows=[json.loads(line) for line in (run/'metrics.jsonl').read_text().splitlines() if line.strip()]
            assert rows, 'No native optimizer metrics'
            assert max(row['optim_step'] for row in rows)==2, rows
            assert rows[-1]['current_step']==2, rows[-1]
            assert any(row['grad_norm']>0 and row['reward']>0 for row in rows), rows
            print(json.dumps({'success':True,'engine':'homellm.training.rl','device':'cpu',
                'weight_delta_l1':delta,'optimizer_metrics':rows,'scope':'tiny random local policy; mechanics, not quality'},indent=2))
        finally:
            processes.shutdown()


if __name__=='__main__':main()
