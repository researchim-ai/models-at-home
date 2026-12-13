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
