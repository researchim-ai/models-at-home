"""Verify the official Cosmos classes with a tiny forward, without Hub downloads."""
def verify():
    import torch
    import cosmos_guardrail
    from diffusers import Cosmos3OmniTransformer, Cosmos3OmniPipeline
    from types import SimpleNamespace
    assert torch.cuda.is_available(), 'Cosmos needs a working NVIDIA driver with CUDA 12.8 support'
    assert torch.cuda.is_bf16_supported(), 'Cosmos needs a BF16-capable GPU'
    torch.manual_seed(42)
    model=Cosmos3OmniTransformer(hidden_size=32, intermediate_size=64, head_dim=16,
        num_attention_heads=2,num_key_value_heads=1,num_hidden_layers=2,latent_channel=4,
        latent_patch_size=2,patch_latent_dim=16,vocab_size=128,rope_axes_dim=[2,3,3],
        hidden_act='relu2',action_dim=8,action_gen=True,qk_norm_for_text=False,use_und_k_norm_for_gen=True)
    # Use the same checkpoint loader as full inference: it preserves protected
    # modules (such as the timestep embedder) in FP32 while loading BF16 weights.
    import tempfile
    with tempfile.TemporaryDirectory(prefix='mah-cosmos-probe-') as folder:
        model.save_pretrained(folder)
        model=Cosmos3OmniTransformer.from_pretrained(folder,torch_dtype=torch.bfloat16,local_files_only=True).to('cuda')
    model.eval();model.set_attention_backend('native')
    stub=SimpleNamespace(transformer=model,vae_scale_factor_temporal=4)
    text=Cosmos3OmniPipeline._prepare_text_segment(stub,[1,2,3],'cuda')
    latent=torch.randn(1,4,2,4,4,device='cuda',dtype=torch.bfloat16)
    vision=Cosmos3OmniPipeline._prepare_vision_segment(stub,latent,True,text['vision_start_temporal_offset'],24.,text['und_len'],'cuda')
    actions=torch.zeros(4,8,device='cuda',dtype=torch.bfloat16)
    act=Cosmos3OmniPipeline._prepare_action_segment(stub,actions,list(range(4)),text['vision_start_temporal_offset'],24.,text['und_len']+vision['num_vision_tokens'],'cuda')
    kwargs={k:text[k] for k in ('input_ids','text_indexes','und_len')}
    kwargs.update({k:vision[k] for k in ('vision_token_shapes','vision_sequence_indexes','vision_mse_loss_indexes','vision_noisy_frame_indexes')})
    kwargs.update({k:act[k] for k in ('action_token_shapes','action_sequence_indexes','action_mse_loss_indexes','action_noisy_frame_indexes')})
    kwargs.update(position_ids=torch.cat([text['text_mrope_ids'],vision['vision_mrope_ids'],act['action_mrope_ids']],1),
        sequence_length=text['und_len']+vision['num_vision_tokens']+act['action_len'],vision_tokens=[latent],
        vision_timesteps=torch.full((vision['num_noisy_vision_tokens'],),500.,device='cuda'),action_tokens=[actions],
        action_timesteps=torch.empty(0,device='cuda'),action_domain_ids=[torch.tensor(6,device='cuda')],return_dict=False)
    with torch.inference_mode():output=model(**kwargs)[0][0]
    assert torch.isfinite(output).all(), 'Cosmos forward produced nonfinite values'
    return dict(checkpoint_roundtrip=True,parameters=sum(p.numel() for p in model.parameters()),prediction_shape=list(output.shape),device=str(output.device),dtype=str(output.dtype),gpu=torch.cuda.get_device_name(0))
