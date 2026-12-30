"""Compatibility layer for VLM training and inference in the installed runtime."""
from pathlib import Path
import json
from backend.services.accelerators.attention import resolve_attention


def adapter_source(source):
    path = Path(source) / 'adapter_config.json'
    if path.is_file():
        return json.loads(path.read_text())['base_model_name_or_path']
    return source


def _normalize_visual_exclusions(model_config):
    """Expand legacy BnB tower names for Transformers path-prefix matching."""
    quant = getattr(model_config, 'quantization_config', None)
    if getattr(model_config, 'model_type', None) != 'qwen3_vl' or not isinstance(quant, dict):
        return
    skip = quant.get('llm_int8_skip_modules') or []
    if quant.get('quant_method') == 'bitsandbytes' and 'visual' in skip and 'model.visual' not in skip:
        # Unsloth Qwen3-VL stores the whole tower (including deepstack mergers)
        # in floating point. Linear4bit cannot load these without quant_state.
        model_config.quantization_config = {**quant, 'llm_int8_skip_modules': [*skip, 'model.visual']}


def load_model(source, config, device):
    import torch
    from transformers import AutoModelForImageTextToText
    dtype = torch.float32 if device != 'cuda' or config.get('mixed_precision') == 'no' else (
        torch.float16 if config.get('mixed_precision') == 'fp16' else torch.bfloat16)
    if device == 'cuda' and dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        raise ValueError('This GPU does not support bf16; select fp16 or no mixed precision')
    attention = resolve_attention(config, device)
    if dtype == torch.float32 and attention == 'flash_attention_2':
        attention = 'sdpa'
    kwargs = dict(trust_remote_code=True, torch_dtype=dtype,
                  attn_implementation=attention)
    if config.get('tuning_method') == 'qlora':
        from transformers import BitsAndBytesConfig
        kwargs['quantization_config'] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    if device == 'cuda':
        kwargs['device_map'] = {'': 0}
    base = adapter_source(source)
    if config.get('training_backend') == 'unsloth':
        from unsloth import FastVisionModel
        model, _ = FastVisionModel.from_pretrained(
            model_name=base, max_seq_length=config['seq_len'], dtype=dtype,
            load_in_4bit=config.get('tuning_method') == 'qlora',
            full_finetuning=config.get('tuning_method') == 'full',
            use_gradient_checkpointing=False,
            fast_inference=False, attn_implementation=attention,
        )
    else:
        from transformers import AutoConfig
        model_config = AutoConfig.from_pretrained(base, trust_remote_code=True)
        _normalize_visual_exclusions(model_config)
        if getattr(model_config, 'quantization_config', None):
            kwargs.pop('quantization_config', None)
        model = AutoModelForImageTextToText.from_pretrained(base, config=model_config, **kwargs)
    if base != source:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, source, is_trainable=False)
    model.config.use_cache = False
    return model


def record_parts(record, prompt='Describe this image.', field_map=None):
    """Use identical column mapping in preflight and training across runtime versions."""
    import inspect
    from homellm.training.vlm_data import _extract_image_refs, _build_messages_from_record
    mapped = dict(record)
    for key, source in (field_map or {}).items():
        if isinstance(source, str) and source in record:
            mapped[key] = record[source]
    refs = _extract_image_refs(record, field_map) if len(inspect.signature(_extract_image_refs).parameters) > 1 else _extract_image_refs(mapped)
    messages = _build_messages_from_record(record, prompt, field_map) if len(inspect.signature(_build_messages_from_record).parameters) > 2 else _build_messages_from_record(mapped, prompt)
    return refs, messages


def training_record(record, config):
    if config.get('stage') != 'vlm_grpo':
        return record, None
    from backend.services.posttraining import objective
    from backend.services.posttraining.preferences import prepare_example

    return prepare_example(record, objective(config.get('grpo_algorithm', 'grpo')).mode)


def policy_metadata(record, config):
    keys = ('task_name','lookup','policy_tools','required_tools','required_calls','environment',
            'observation_format','policy_turn_limit')
    metadata = {k:record[k] for k in keys if k in record}
    if config.get('stage') == 'vlm_grpo' and 'state_images' in record:
        if config.get('policy_turns',1)<2 or config.get('grpo_algorithm','grpo')!='grpo':
            raise ValueError('State images require multi-turn VLM GRPO')
        metadata['state_images'] = record['state_images']
    if config.get('stage') == 'vlm_grpo':
        from backend.services.environments.online import needs_interaction
        from backend.services.trainers.interaction import lookup_table
        turns = config.get('policy_turns', 1)
        if turns > 1:
            lookup_table({'metadata': metadata}, turns)
        elif needs_interaction(metadata):
            raise ValueError('Interactive VLM tasks require multiple policy turns')
    return metadata


def generation_prompt(processor, messages, config):
    thinking = config.get('enable_thinking')
    options = {} if thinking is None else {'enable_thinking': thinking}
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **options)


def runtime_types(config=None):
    config = config or {}
    import torch
    from homellm.training.vlm_data import VLMJsonlDataset, VLMDataCollator

    class Dataset(VLMJsonlDataset):
        def __init__(self,*args,**kwargs):
            import inspect
            self.record_limit = kwargs.pop('record_limit', None)
            self.field_map=kwargs.pop('field_map',config.get('vlm_columns'))
            if 'field_map' in inspect.signature(VLMJsonlDataset.__init__).parameters:
                kwargs['field_map']=self.field_map
            super().__init__(*args,**kwargs)

        def _load(self):
            from homellm.training.vlm_data import (_extract_image_refs, _build_messages_from_record,
                                                  _extract_target_text)
            with self.file_path.open(encoding='utf-8') as handle:
                for line_number, line in enumerate(handle, 1):
                    if not line.strip():
                        continue
                    try:
                        record, targets = training_record(json.loads(line), config)
                        refs, messages = record_parts(record, self.prompt_for_caption, getattr(self, 'field_map', config.get('vlm_columns')))
                        if not refs or not messages:
                            raise ValueError('Missing image references or conversation')
                        self.examples.append({'messages': messages, 'targets': targets, 'image_refs': refs,
                            'target_text': _extract_target_text(record, messages), 'metadata': policy_metadata(record, config)})
                        if self.record_limit is not None and len(self.examples) >= self.record_limit:
                            break
                    except Exception as exc:
                        raise ValueError(f'{self.file_path}, line {line_number}: {exc}') from exc

        def __getitem__(self, index):
            value = dict(super().__getitem__(index))
            base = Path(config['data_base_dir']) if config.get('data_base_dir') and str(self.file_path) == config.get('data_path') else self.base_dir
            if value.get('metadata', {}).get('state_images') is not None:
                from backend.services.trainers.frames import resolve_frames
                value['metadata'] = dict(value['metadata'])
                resolve_frames(value['metadata'], base)
            value['image_refs'] = [str((base / ref).resolve()) if not ref.startswith(('http://', 'https://', 'file://'))
                                   and not Path(ref).is_absolute() else ref for ref in value['image_refs']]
            return value

    class Collator(VLMDataCollator):
        def _load_example_images(self, example):
            parent_loader = getattr(super(), '_load_example_images', None)
            if parent_loader:
                images = parent_loader(example)
            else:
                from homellm.training.vlm_data import load_image
                images = [load_image(ref, self.base_dir) for ref in example['image_refs']]
                images = [image for image in images if image is not None]
            if len(images) != len(example['image_refs']):
                raise ValueError('An image failed to load; refusing to change the multimodal example silently')
            return images

        @staticmethod
        def _images_arg(images):
            return images[0] if len(images) == 1 else images

        def _build_inputs(self, prepared):
            if not prepared:
                raise ValueError('Empty VLM batch')
            # The legacy base collator expects raw examples and truncates them.
            # This adapter owns preparation and checks expanded image tokens itself.
            return self.processor(text=[text for _, _, text in prepared],
                images=[self._images_arg(images) for _, images, _ in prepared],
                return_tensors='pt', padding=True, truncation=False)

        def _collect_special_token_ids(self):
            tokenizer = self.processor.tokenizer
            tokens = super()._collect_special_token_ids()
            return [value for value in tokens if value != tokenizer.unk_token_id]

        def __call__(self, examples):
            prepared = [(example, self._load_example_images(example), self._build_text(example['messages'])) for example in examples]
            batch = self._build_inputs(prepared)
            ids = batch['input_ids']
            if ids.shape[1] > self.max_length:
                raise ValueError(f'Expanded image/text sequence ({ids.shape[1]}) exceeds seq_len ({self.max_length}); reduce image resolution or increase seq_len')
            labels = ids.clone()
            if self.assistant_only_loss:
                labels.fill_(-100)
                for row, (example, images, _) in enumerate(prepared):
                    for index, message in enumerate(example['messages']):
                        if message['role'] != 'assistant':
                            continue
                        def prefix(messages, generation):
                            # Some templates tokenize the empty reasoning block differently
                            # from the generation prefix. Only accept an exact token match.
                            offset = int(batch['attention_mask'][row].nonzero()[0].item())
                            if generation:
                                candidates = [generation_prompt(self.processor, messages, config)]
                                if config.get('enable_thinking') is None and '<think>' in candidates[0]:
                                    candidates.append(generation_prompt(self.processor, messages, {'enable_thinking': False}))
                            else:
                                candidates = [self._build_text(messages)]
                            for text in candidates:
                                result = self.processor(text=[text], images=[self._images_arg(images)], return_tensors='pt', padding=False)
                                tokens = result['input_ids'][0]
                                if torch.equal(ids[row, offset:offset + len(tokens)], tokens):
                                    return offset + len(tokens)
                            raise ValueError('Chat template does not produce a stable prefix; assistant-only labels cannot be verified')
                        start = prefix(example['messages'][:index], True)
                        end = prefix(example['messages'][:index + 1], False)
                        labels[row, start:end] = ids[row, start:end]
            labels[batch['attention_mask'] == 0] = -100
            for token_id in self._collect_special_token_ids():
                labels[ids == token_id] = -100
            if any(not (row[1:] != -100).any() for row in labels):
                raise ValueError('A VLM example contains no next-token training targets after masking')
            batch['labels'] = labels
            return batch
    return Dataset, Collator


def apply_adapters(model, config):
    from homellm.training import vlm_common
    if config.get('deterministic_training'):
        # Loading/quantizing a checkpoint can consume RNG state before LoRA initialization.
        from accelerate.utils import set_seed
        set_seed(config['seed'])
    if config.get('training_backend') == 'unsloth':
        from unsloth import FastVisionModel
        if config['tuning_method'] != 'full':
            model = FastVisionModel.get_peft_model(model,
                random_state=config.get('seed', 42),
                use_rslora=config.get('peft_variant')=='rslora',
                r=config['lora_r'], lora_alpha=config['lora_alpha'],
                lora_dropout=config['lora_dropout'],
                target_modules=config.get('lora_target_modules') or 'all-linear',
                modules_to_save=config.get('lora_modules_to_save') or None,
                finetune_vision_layers=not config.get('freeze_vision_tower', False),
                finetune_language_layers=not config.get('freeze_language_model', False),
                use_gradient_checkpointing=False,
            )
        FastVisionModel.for_training(model, use_gradient_checkpointing=config['gradient_checkpointing'])
    else:
        model = vlm_common.apply_vlm_lora(model, config)
    vlm_common.apply_vlm_freeze_policy(model, config)
    if not any(param.requires_grad for param in model.parameters()):
        raise ValueError('Freeze/LoRA settings leave no trainable parameters')
    return model


def configure(config):
    if config.get('optimizer', 'adamw') in ('adamw', 'adamw_hf'):
        config['optimizer']='adamw_torch'
    from homellm.training import vlm_sft
    vlm_sft.load_vlm_model = load_model
    vlm_sft.VLMJsonlDataset, vlm_sft.VLMDataCollator = runtime_types(config)
    vlm_sft.apply_vlm_lora = apply_adapters
