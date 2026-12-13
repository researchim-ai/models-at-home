"""Real upstream LLaDA/iLLaDA classes with tiny random configs (not 8B weights)."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from transformers import AutoConfig,AutoModel
from peft import get_peft_model,LoraConfig
from backend.services.diffusion.catalog import model_info
from backend.services.diffusion.models import masked_loss,sample_text

torch.set_num_threads(2)
for model_id in ['llada','illada']:
    info=model_info(model_id)
    config=AutoConfig.from_pretrained(info['repo_id'],revision=info['revision'],trust_remote_code=True)
    settings=dict(vocab_size=64,mask_token_id=63,pad_token_id=0,bos_token_id=1,eos_token_id=2)
    if model_id=='llada':settings.update(embedding_size=64,d_model=32,n_heads=4,n_kv_heads=4,n_layers=1,mlp_hidden_size=64,max_sequence_length=64,init_device='cpu',block_group_size=1)
    else:settings.update(hidden_size=32,intermediate_size=64,num_attention_heads=4,num_key_value_heads=2,num_hidden_layers=1,max_position_embeddings=64,head_dim=8)
    for name,value in settings.items():setattr(config,name,value)
    config.use_cache=False
    model=AutoModel.from_config(config,trust_remote_code=True)
    ids=torch.tensor([[1,3,4,5,6,2]]);attention=torch.ones_like(ids);eligible=torch.tensor([[False,False,True,True,True,True]])
    for method in ['full','lora']:
        if method=='lora':model=get_peft_model(model,LoraConfig(r=2,lora_alpha=4,target_modules='all-linear',bias='none'))
        optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.001)
        model.train()
        for _ in range(2):
            optimizer.zero_grad();loss=masked_loss(model,ids,eligible,attention,63);loss.backward();optimizer.step()
        assert torch.isfinite(loss)
        model.eval();result=sample_text(model,ids[:,:2],8,4,63)
        assert result.shape==(1,8) and not (result==63).any()
        print(f'PASS {model_id} {method}: upstream class, real masked loss/backward, iterative generation',flush=True)

# Optional full Studio round-trip with real tokenizers and tiny hidden layers.
# Only tokenizer/config/code assets are fetched; 8B weights are never downloaded.
if '--roundtrip' in sys.argv:
    import json
    import tempfile
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    from backend.services.diffusion.runtime import train,generate
    for model_id in ['llada','illada']:
        info=model_info(model_id)
        snapshot=snapshot_download(info['repo_id'],revision=info['revision'],allow_patterns=['*.json','*.py','*.model','vocab.*','merges.txt'])
        tokenizer=AutoTokenizer.from_pretrained(snapshot,trust_remote_code=True,local_files_only=True,fix_mistral_regex=False)
        config=AutoConfig.from_pretrained(snapshot,trust_remote_code=True,local_files_only=True)
        settings=dict(mask_token_id=info['mask_id'],max_position_embeddings=128)
        if model_id=='llada':settings.update(d_model=32,n_heads=4,n_kv_heads=4,n_layers=1,mlp_hidden_size=64,max_sequence_length=128,init_device='cpu',block_group_size=1)
        else:settings.update(hidden_size=32,intermediate_size=64,num_attention_heads=4,num_key_value_heads=2,num_hidden_layers=1,head_dim=8)
        for name,value in settings.items():setattr(config,name,value)
        config.use_cache=False
        with tempfile.TemporaryDirectory(prefix='mah-dllm-roundtrip-') as temporary:
            root=Path(temporary);base=root/'base'
            model=AutoModel.from_config(config,trust_remote_code=True)
            model.save_pretrained(base,safe_serialization=True);tokenizer.save_pretrained(base)
            reloaded=AutoTokenizer.from_pretrained(base,trust_remote_code=True,local_files_only=True,fix_mistral_regex=False)
            for sample in ['Hello, мир! 123.\n','one  two\nthree','Color?']:
                assert tokenizer.encode(sample)==reloaded.encode(sample), 'Tokenizer changed after export'
            data=root/'data.jsonl';data.write_text(json.dumps({'prompt':'Color?', 'response':'red'})+'\n')
            for method in ['full','lora']:
                c=dict(model_id=model_id,operation='train',model_path=str(base),adapter_path='',dataset_path=str(data),device='cpu',seed=42,image_size=32,seq_len=128,batch_size=1,max_steps=2,save_every=1,learning_rate=.0001,tuning_method=method,resume_from_checkpoint='',output_dir=str(root/method),sampling_steps=4,max_new_tokens=8,temperature=0.,prompt='Hi',allow_model_code=True,cpu_offload=False,guidance_scale=0.)
                trained=train(c,root/f'{method}.json')
                output=generate({**c,'model_path':trained['export_path'] if method=='full' else str(base),'adapter_path':trained['export_path'] if method=='lora' else ''},root/f'generated-{method}')
                assert len(output['tokens'])==8
                resumed=train({**c,'max_steps':3,'resume_from_checkpoint':str(root/method/'checkpoint-2'),'output_dir':str(root/f'{method}-resume')},root/f'{method}-resume.json')
                assert resumed['current_step']==3
                print(f'PASS Studio {model_id}/{method}: real tokenizer, train, export reload, generation, optimizer resume',flush=True)
