"""Append Qwen vision observations to the causal history of an ACT trajectory."""

from pathlib import Path


def resolve_frames(metadata, base):
    mapping = metadata.get('state_images')
    if mapping is None:
        return
    if 'ACT' not in metadata.get('policy_tools', []) or not isinstance(mapping, dict) or not mapping:
        raise ValueError('state_images must map ACT states to local images')
    states = metadata['environment']['states']
    root = Path(base).resolve()
    resolved = {}
    for state, relative in mapping.items():
        if state not in states or not isinstance(relative, str) or Path(relative).is_absolute():
            raise ValueError('Provide a relative image path for each named ACT state')
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f'Invalid state image for {state}')
        resolved[state] = str(path)
    metadata['state_images'] = resolved


def encode_frame(processor, config, path):
    from homellm.training.vlm_data import load_image

    image = load_image(path)
    if image is None:
        raise ValueError('Could not decode a state image')
    result = processor.image_processor(images=[image], return_tensors='pt')
    if 'image_grid_thw' not in result or 'pixel_values' not in result:
        raise ValueError('State frames require a Qwen-compatible image grid')
    grid = result['image_grid_thw']
    merge = processor.image_processor.merge_size
    n = int(grid.prod()) // (merge * merge)
    ids = tuple(
        getattr(config, k, None)
        for k in ('vision_start_token_id', 'image_token_id', 'vision_end_token_id')
    )
    if n < 1 or any(type(v) is not int for v in ids):
        raise ValueError('Missing Qwen vision boundary tokens or empty frame')
    return dict(
        pixel_values=result['pixel_values'].cpu(),
        image_grid_thw=grid.cpu(),
        tokens=[ids[0], *([ids[1]] * n), ids[2]],
    )


def with_frames(inputs, frames):
    """Use exactly the same observations for sampling, reference scoring and backward."""
    if not frames:
        return inputs
    import torch

    out = dict(inputs)
    for key in ('pixel_values', 'image_grid_thw'):
        original = inputs[key]
        out[key] = torch.cat([original] + [f[key].to(original) for f in frames], dim=0)
    if 'mm_token_type_ids' in out:
        out['mm_token_type_ids'] = out['mm_token_type_ids'].masked_fill(
            inputs['input_ids'] == frames[0]['tokens'][1], 1
        )
    return out


class VisualTurns:
    def __init__(self, trainer, paths, count):
        self.trainer = trainer
        self.paths = paths
        self.cache = {}
        self.histories = [[] for _ in range(count)]

    def offer(self, index, call):
        if not call.get('found') or call.get('next_state') not in self.paths:
            return None
        path = self.paths[call['next_state']]
        if path not in self.cache:
            self.cache[path] = encode_frame(self.trainer.processor, self.trainer.model.config, path)
        return self.cache[path]
