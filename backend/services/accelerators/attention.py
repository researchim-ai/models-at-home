def resolve_attention(config,device):
    explicit=config.get('attn_implementation')
    if explicit:
        return explicit
    if device=='cuda' and config.get('use_flash_attention'):
        import importlib.util
        if importlib.util.find_spec('flash_attn') is not None:
            return 'flash_attention_2'
    return 'sdpa'
