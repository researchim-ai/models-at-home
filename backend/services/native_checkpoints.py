"""Strict native weight restore, including aliases omitted by HF safetensors."""


def load_full_state(model,weights):
    current=model.state_dict()
    def identity(value):
        return (value.untyped_storage().data_ptr(),value.storage_offset(),tuple(value.shape),value.dtype,value.device)
    loaded_aliases={identity(value) for name,value in current.items() if name in weights and value.numel()>0}
    result=model.load_state_dict(weights,strict=False)
    missing=[name for name in result.missing_keys
             if not current[name].numel() or identity(current[name]) not in loaded_aliases]
    if missing or result.unexpected_keys:
        raise ValueError(f'Native checkpoint weights differ: missing={missing}, unexpected={result.unexpected_keys}')


def initialize_adapter(model, directory):
    """Start a fresh policy optimizer from compatible SFT LoRA tensors only."""
    from pathlib import Path
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    weights = load_file(str(Path(directory) / 'adapter_model.safetensors'))
    result = set_peft_model_state_dict(model, weights)
    missing = [key for key in result.missing_keys if 'lora_' in key or 'modules_to_save' in key]
    if result.unexpected_keys or missing:
        raise ValueError(f'Adapter handoff mismatch: missing={missing}, unexpected={result.unexpected_keys}')
