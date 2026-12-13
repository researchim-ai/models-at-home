"""Offline GPU integration for LLM Unsloth SFT/GRPO on a tiny actual Qwen3.
Run with an isolated Unsloth Python. No model/dataset downloads are needed.
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--backend',choices=['transformers','unsloth'],default='unsloth')
    parser.add_argument('--stage',choices=['sft','grpo'],default='sft')
    parser.add_argument('--method',choices=['lora','qlora'],default='lora')
    parser.add_argument('--result')
    parser.add_argument('--cpu',action='store_true',help='Plain Torch CPU path, including requested Liger fallback')
    parser.add_argument('--liger',action='store_true',help='Exercise actual Liger instance patch and fused CE in plain SFT')
    args=parser.parse_args()
    if args.cpu and (args.backend!='transformers' or args.method=='qlora'):
        parser.error('--cpu requires plain Transformers LoRA')
    if args.liger and (args.backend!='transformers' or args.stage!='sft'):
        parser.error('--liger requires --backend transformers --stage sft')
    with tempfile.TemporaryDirectory(prefix='mah-llm-unsloth-') as temporary:
        os.environ.update(MODELS_AT_HOME_ROOT=temporary,CUDA_VISIBLE_DEVICES='' if args.cpu else '1',CUDA_DEVICE_ORDER='PCI_BUS_ID',
            HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',MAH_LLM_PYTHON=sys.executable)
        if args.backend=='unsloth':
            import unsloth
        import torch
        from tokenizers import Tokenizer,models,pre_tokenizers
        from transformers import PreTrainedTokenizerFast,Qwen3Config,Qwen3ForCausalLM
        from fastapi.testclient import TestClient
        from backend.api import app
        from backend.services import processes
        torch.manual_seed(42)
        root=Path(temporary)
        words=['[UNK]','[PAD]','[EOS]','[BOS]','red','blue','green','color','answer','?']
        raw=Tokenizer(models.WordLevel({word:i for i,word in enumerate(words)},unk_token='[UNK]'))
        raw.pre_tokenizer=pre_tokenizers.Whitespace()
        tokenizer=PreTrainedTokenizerFast(tokenizer_object=raw,unk_token='[UNK]',pad_token='[PAD]',eos_token='[EOS]',bos_token='[BOS]')
        tokenizer.chat_template="{% for message in messages %}{{ message['content'] + ' ' }}{% endfor %}{% if not add_generation_prompt %}{{ eos_token }}{% endif %}"
        base=root/'base';tokenizer.save_pretrained(base)
        model=Qwen3ForCausalLM(Qwen3Config(vocab_size=len(words),hidden_size=64,intermediate_size=128,
            num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,head_dim=16,
            max_position_embeddings=1024,eos_token_id=2,pad_token_id=1,bos_token_id=3,tie_word_embeddings=False))
        model.save_pretrained(base)
        data=root/'data.jsonl'
        row={'prompt':'color ?', 'answer':'red'} if args.stage=='grpo' else {'messages':[
            {'role':'user','content':'color ?'},{'role':'assistant','content':'red'}]}
        data.write_text((json.dumps(row)+'\n')*16)
        settings=dict(merge_lora=args.backend=='transformers',stage=args.stage,model_path=str(base),dataset_path=str(data),training_backend='unsloth' if args.backend=='unsloth' else 'models-at-home',
            tuning_method=args.method,use_lora=True,lora_r=4,lora_alpha=8,lora_dropout=0.,
            lora_target_modules=['q_proj','v_proj'],batch_size=1,gradient_accumulation=1,max_steps=2,
            warmup_steps=0,learning_rate=.001,save_every=1,log_every=1,mixed_precision='no' if args.cpu else 'bf16',
            use_flash_attention=False,use_liger=args.liger,liger_fused_ce=args.liger,gpu_ids=[] if args.cpu else [1],
            seq_len=128,sft_max_seq_length=128,grpo_prompt_batch_size=1,grpo_train_batch_size=2,
            grpo_group_size=8,grpo_max_new_tokens=4,grpo_max_prompts=4,grpo_kl_weight=0.)
        if args.stage=='grpo':
            settings.update(grpo_reward_fn='custom',grpo_max_new_tokens=8,grpo_reward_rules=[{'reward_formula':'len({{response}}) / 100.0'}])
        client=TestClient(app)
        try:
            response=client.post('/api/training/start',json=settings)
            assert response.status_code==200,response.text
            identifier=response.json()['run_id'];run=root/'.runs'/identifier
            deadline=time.monotonic()+600
            while time.monotonic()<deadline:
                result=client.get(f'/api/training/runs/{identifier}').json()
                if result['status']=='error':raise AssertionError((run/'stderr.log').read_text()[-12000:])
                if not processes.is_running(run):
                    assert result['status']=='completed',result
                    break
                time.sleep(.3)
            else:raise AssertionError((run/'stderr.log').read_text()[-12000:])
            monitored=client.get(f'/api/training/runs/{identifier}/metrics').json()
            assert monitored['history'], monitored
            snapshot=json.loads((run/'metrics.json').read_text())
            assert snapshot.get('loss_history') and all(math.isfinite(v) for v in snapshot['loss_history']),snapshot
            from safetensors.torch import load_file
            final=Path(result['config']['output_dir'])/'final_model'
            if (final/'adapter_model.safetensors').exists():
                weights=load_file(str(final/'adapter_model.safetensors'))
                assert any('lora_B' in key and value.abs().sum().item()>0 for key,value in weights.items()), 'LoRA weights did not update'
            else:
                restored,loading=Qwen3ForCausalLM.from_pretrained(final,output_loading_info=True)
                assert not loading['missing_keys'] and not loading['unexpected_keys'], loading
                before=model.state_dict()
                delta=sum((value-before[key].to(value.dtype)).abs().sum().item() for key,value in restored.state_dict().items())
                assert delta>0,'Exported policy weights did not update'
            if args.stage=='grpo':
                assert any(value>0 for value in snapshot['reward_history']), snapshot
            if args.liger and not args.cpu:
                log=(run/'stderr.log').read_text()
                assert 'Liger instance patch applied to qwen3' in log,log[-8000:]
                assert 'LigerFusedLinearCrossEntropyLoss активирован!' in log,log[-8000:]
            report={'cpu':args.cpu,'liger_requested':args.liger,'liger':args.liger and not args.cpu,'weights_changed':True,'success':True,'stage':args.stage,'method':args.method,'backend':args.backend,
                'scope':'tiny Qwen3 mechanics, not quality; GRPO uses a synthetic completion-length reward','metrics':snapshot}
            if args.result:Path(args.result).write_text(json.dumps(report,indent=2))
            print(json.dumps(report,indent=2))
        finally:processes.shutdown()


if __name__=='__main__':main()
