"""Offline API proof: native policy updates and exact optimizer/RNG/rollout resume."""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from backend.services.posttraining import REGISTRY


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--backend',choices=['transformers','unsloth'],default='transformers')
    parser.add_argument('--method',choices=['full','lora','qlora'],default='lora')
    parser.add_argument('--algorithm',choices=tuple(REGISTRY),default='grpo')
    parser.add_argument('--gpu-id',type=int,default=1)
    parser.add_argument('--cpu',action='store_true')
    parser.add_argument('--precision',choices=['no','bf16','fp16'])
    parser.add_argument('--tie-embeddings',action='store_true')
    parser.add_argument('--check-scheduler',action='store_true')
    parser.add_argument('--check-budget',action='store_true')
    parser.add_argument('--result')
    args=parser.parse_args()
    if args.cpu and (args.backend=='unsloth' or args.method=='qlora'):parser.error('Unsloth/QLoRA require CUDA')
    if args.cpu and args.precision in ('bf16','fp16'):parser.error('CPU proof uses Float32')
    with tempfile.TemporaryDirectory(prefix='mah-native-text-proof-') as temporary:
        os.environ.update(MODELS_AT_HOME_ROOT=temporary,CUDA_VISIBLE_DEVICES='' if args.cpu else str(args.gpu_id),
            CUDA_DEVICE_ORDER='PCI_BUS_ID',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
            MAH_LLM_PYTHON=sys.executable,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
        if args.backend=='unsloth':
            os.environ['UNSLOTH_RETURN_LOGITS']='1'
            import unsloth
        import torch
        from tokenizers import Tokenizer,models,pre_tokenizers
        from transformers import PreTrainedTokenizerFast,Qwen3Config,Qwen3ForCausalLM
        from safetensors.torch import load_file
        from fastapi.testclient import TestClient
        from backend.api import app
        from backend.services import processes
        torch.manual_seed(42)
        root=Path(temporary);base=root/'base'
        words=['[UNK]','[PAD]','[EOS]','[BOS]','red','blue','green','color','answer','?']
        raw=Tokenizer(models.WordLevel({word:i for i,word in enumerate(words)},unk_token='[UNK]'))
        raw.pre_tokenizer=pre_tokenizers.Whitespace()
        tokenizer=PreTrainedTokenizerFast(tokenizer_object=raw,unk_token='[UNK]',pad_token='[PAD]',eos_token='[EOS]',bos_token='[BOS]')
        tokenizer.chat_template="{% for message in messages %}{{ message['content'] + ' ' }}{% endfor %}"
        tokenizer.save_pretrained(base)
        Qwen3ForCausalLM(Qwen3Config(vocab_size=len(words),hidden_size=32,intermediate_size=64,
            num_hidden_layers=1,num_attention_heads=4,num_key_value_heads=2,head_dim=8,
            max_position_embeddings=256,eos_token_id=2,pad_token_id=1,bos_token_id=3,tie_word_embeddings=args.tie_embeddings)).save_pretrained(base)
        data=root/'data.jsonl'
        data.write_text('\n'.join(json.dumps({'prompt':prompt,'answer':'secret-reference'}) for prompt in ['color ?','answer ?','blue color ?'])+'\n')
        config=dict(stage='grpo',model_path=str(base),dataset_path=str(data),
            training_backend='unsloth' if args.backend=='unsloth' else 'models-at-home',
            tuning_method=args.method,use_lora=args.method!='full',lora_r=4,lora_alpha=8,lora_dropout=0.,
            lora_target_modules=['q_proj','v_proj'],mixed_precision=args.precision or ('no' if args.cpu else 'bf16'),
            gpu_ids=[] if args.cpu else [args.gpu_id],learning_rate=.001,max_steps=6,warmup_steps=0,
            grpo_algorithm=args.algorithm,grpo_prompt_batch_size=2,grpo_group_size=4,
            grpo_train_batch_size=3,gradient_accumulation=1,grpo_max_new_tokens=8,
            grpo_max_prompts=12,grpo_kl_weight=.04,grpo_reward_fn='custom',
            grpo_reward_rules=[{'reward_formula':'len({{response}}) / 100.0'}],
            sdpo_success_threshold=.001,save_every=1,log_every=1,merge_lora=False,
            seq_len=128,use_liger=False,use_flash_attention=False,grad_checkpoint=True)
        client=TestClient(app)
        def start(settings):
            response=client.post('/api/training/start',json=settings)
            assert response.status_code==200,response.text
            return response.json()['run_id']
        def complete(identifier):
            deadline=time.monotonic()+600
            while time.monotonic()<deadline:
                result=client.get('/api/training/runs/'+identifier).json()
                if result['status']=='error':raise AssertionError((root/'.runs'/identifier/'stderr.log').read_text()[-12000:])
                if result['status']=='completed' and not processes.is_running(root/'.runs'/identifier):return result
                time.sleep(.2)
            raise AssertionError('Native text smoke timed out')
        def weights(run):
            filename='model.safetensors' if args.method=='full' else 'adapter_model.safetensors'
            return load_file(str(Path(run['config']['output_dir'])/'final_model'/filename))
        try:
            baseline=complete(start(config))
            checkpoint=Path(baseline['config']['output_dir'])/'checkpoint-2'
            state=torch.load(checkpoint/'native_state.pt',weights_only=False,map_location='cpu')
            assert state['pending'] and state['cursor']>0, 'Proof must exercise pending rollout restore'
            resumed=complete(start({**config,'resume_from_checkpoint':str(checkpoint)}))
            expected,actual=weights(baseline),weights(resumed)
            assert expected.keys()==actual.keys()
            assert all(torch.equal(expected[key],actual[key]) for key in expected),'Resume weights differ from uninterrupted training'
            b=torch.load(Path(baseline['config']['output_dir'])/'checkpoint-6/native_state.pt',weights_only=False,map_location='cpu')
            a=torch.load(Path(resumed['config']['output_dir'])/'checkpoint-6/native_state.pt',weights_only=False,map_location='cpu')
            assert a['cursor']==b['cursor'] and a['generated']==b['generated'] and len(a['pending'])==len(b['pending'])
            assert a['cursor']>state['cursor'],'Proof must generate new rollouts after resume to test RNG'
            assert torch.equal(a['torch_rng'],b['torch_rng'])
            if a['cuda_rng'] is not None:
                assert len(a['cuda_rng'])==len(b['cuda_rng'])
                assert all(torch.equal(x,y) for x,y in zip(a['cuda_rng'],b['cuda_rng']))
            def same(left,right):
                if isinstance(left,torch.Tensor):return torch.equal(left,right)
                if isinstance(left,dict):return left.keys()==right.keys() and all(same(left[k],right[k]) for k in left)
                if isinstance(left,(list,tuple)):return len(left)==len(right) and all(same(x,y) for x,y in zip(left,right))
                return left==right
            assert same(a['optimizer'],b['optimizer']),'Optimizer state differs'
            assert same(a['scheduler'],b['scheduler']),'Scheduler state differs'
            assert same(a['scaler'],b['scaler']),'Scaler state differs'
            for left,right in zip(a['pending'],b['pending']):
                for key in ('sequences','action_log_probs','log_probs_ref','advantages','returns','action_mask'):
                    assert same(getattr(left,key),getattr(right,key)),f'Pending {key} differs' 
            stats=json.loads((root/'.runs'/baseline['run_id']/'metrics.json').read_text())
            assert stats['rl_engine']=='homellm_text_native_v1'
            assert stats['native_loss_class'].startswith('homellm.training.rl.loss.')
            assert any(value>0 for value in stats['grad_norm_history'])
            if args.algorithm=='sdpo':
                assert stats['sdpo_teacher_forwards']>0 and any(v>0 for v in stats['sdpo_distill_history'])
            samples=client.get('/api/training/runs/'+baseline['run_id']+'/grpo-samples').json()
            assert 'secret-reference' not in json.dumps([row.get('prompt') for row in samples.get('samples',[])])
            # An extended plan is valid continuation, distinct from same-plan bitwise equality.
            short=complete(start({**config,'max_steps':2}))
            response=client.post('/api/training/runs/'+short['run_id']+'/continue',json={'max_steps':4})
            assert response.status_code==200,response.text
            extended=complete(response.json()['run_id'])
            assert extended['current_step']==4
            if args.check_budget:
                limited=complete(start({**config,'grpo_max_prompts':2}))
                assert 0<limited['current_step']<6
                new_target=limited['current_step']+1
                response=client.post('/api/training/runs/'+limited['run_id']+'/continue',json={'max_steps':new_target})
                assert response.status_code==400 and 'budget' in response.text,response.text
                response=client.post('/api/training/runs/'+limited['run_id']+'/continue',json={'max_steps':new_target,'max_prompts':4})
                assert response.status_code==200,response.text
                assert complete(response.json()['run_id'])['current_step']==new_target
            if args.check_scheduler:
                original=complete(start({**config,'max_steps':2,'scheduler_resync_on_resume':False}))
                response=client.post('/api/training/runs/'+original['run_id']+'/continue',json={'max_steps':4})
                assert response.status_code==200,response.text
                preserved=complete(response.json()['run_id'])
                preserved_state=torch.load(Path(preserved['config']['output_dir'])/'checkpoint-4/native_state.pt',map_location='cpu',weights_only=False)
                assert preserved_state['scheduler_horizon']==2
                assert preserved_state['optimizer']['param_groups'][0]['lr']==0.
                assert all(torch.equal(value,weights(preserved)[key]) for key,value in weights(original).items())
            report={'scheduler_preservation_checked':args.check_scheduler,'tied_embeddings':args.tie_embeddings,'budget_extension_checked':args.check_budget,'success':True,'backend':args.backend,'method':args.method,'algorithm':args.algorithm,
                'precision':config['mixed_precision'],'engine':stats['rl_engine'],'loss_class':stats['native_loss_class'],
                'bitwise_equal_weights':True,'rng_equal':True,'optimizer_scheduler_scaler_equal':True,'pending_values_equal':True,'pending_rollouts_restored':len(state['pending']),
                'new_rollouts_after_resume':True,'api_continue_2_to_4':True,
                'grad_norm':stats['grad_norm_history'],'reward_std':stats['reward_std_history'],
                'teacher_forwards':stats.get('sdpo_teacher_forwards',0),
                'scope':'Tiny local Qwen3 and synthetic length reward; execution/resume proof, not model quality'}
            if args.result:Path(args.result).write_text(json.dumps(report,indent=2))
            print(json.dumps(report,indent=2))
        finally:processes.shutdown()


if __name__=='__main__':main()
