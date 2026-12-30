"""
Unsloth backend для SFT тренировки.
Использует оптимизации Unsloth для ускорения и экономии памяти.

Особенности:
- 2x быстрее обучение
- До 70% меньше VRAM
- Triton ядра (RMSNorm, RoPE, SwiGLU)
- Smart Gradient Checkpointing
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional

import torch

logger = logging.getLogger(__name__)


def is_unsloth_available() -> bool:
    """Проверяет доступность Unsloth."""
    try:
        import unsloth
        return True
    except ImportError:
        return False


def create_sft_trainer(trainer_class, arguments_class, training_options, model, tokenizer, dataset, max_length):
    """Route SFT fields to their actual API owner in modern and legacy TRL."""
    import inspect
    argument_fields = inspect.signature(arguments_class.__init__).parameters
    trainer_fields = inspect.signature(trainer_class.__init__).parameters
    options = dict(training_options)
    trainer_options = dict(model=model, train_dataset=dataset)
    if 'processing_class' in trainer_fields:
        trainer_options['processing_class'] = tokenizer
    elif 'tokenizer' in trainer_fields:
        trainer_options['tokenizer'] = tokenizer
    else:
        raise RuntimeError('Unsupported SFTTrainer API: no tokenizer/processing_class argument')
    if 'max_length' in argument_fields:
        options['max_length'] = max_length
    elif 'max_seq_length' in argument_fields:
        options['max_seq_length'] = max_length
    elif 'max_seq_length' in trainer_fields:
        trainer_options['max_seq_length'] = max_length
    else:
        raise RuntimeError('Unsupported SFT API: sequence length cannot be configured')
    for key, value in [('dataset_text_field', 'text'), ('packing', False)]:
        if key in argument_fields:
            options[key] = value
        elif key in trainer_fields:
            trainer_options[key] = value
        else:
            raise RuntimeError(f'Unsupported SFT API: {key} cannot be configured')
    trainer_options['args'] = arguments_class(**options)
    return trainer_class(**trainer_options)


def run_unsloth_sft(
    config: Dict[str, Any],
    metrics_logger: Any,
) -> None:
    """
    Запуск SFT тренировки с использованием Unsloth backend.
    
    Args:
        config: Конфигурация тренировки
        metrics_logger: Логгер метрик для UI
    """
    # ВАЖНО: Unsloth должен импортироваться ПЕРВЫМ, до transformers/trl
    try:
        from unsloth import FastLanguageModel
        from unsloth import is_bfloat16_supported
    except ImportError as e:
        raise ImportError(
            "Unsloth не установлен. Установите через: pip install unsloth\n"
            f"Ошибка: {e}"
        )
    
    from trl import SFTTrainer
    try:
        from trl import SFTConfig as TrainingArguments
    except ImportError:
        from transformers import TrainingArguments
    
    from datasets import load_dataset, Dataset
    from transformers import DataCollatorForSeq2Seq
    
    metrics_logger.update(status="loading_model", backend="unsloth")
    
    # === Параметры ===
    base_model_path = config.get("base_model_path")
    if not base_model_path:
        raise ValueError("base_model_path required for SFT")
    
    max_seq_length = config.get("seq_len", 2048)
    dtype = None  # Auto-detect
    
    # Precision
    mixed_precision = config.get("mixed_precision", "bf16")
    if mixed_precision == "bf16" and is_bfloat16_supported():
        dtype = torch.bfloat16
    elif mixed_precision == "fp16":
        dtype = torch.float16
    else:
        dtype = torch.float32
    
    # LoRA config
    use_lora = config.get("use_lora", True)
    lora_r = config.get("lora_r", 16)
    lora_alpha = config.get("lora_alpha", 32)
    lora_dropout = config.get("lora_dropout", 0.0)
    
    # Quantization
    load_in_4bit = config.get("tuning_method") == "qlora"
    
    # === Загрузка модели через Unsloth ===
    logger.info(f"🦥 Unsloth: Loading model from {base_model_path}")
    logger.info(f"   max_seq_length={max_seq_length}, dtype={dtype}, load_in_4bit={load_in_4bit}")
    
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=base_model_path,
        max_seq_length=max_seq_length,
        dtype=dtype,
        load_in_4bit=load_in_4bit,
        full_finetuning=not use_lora,
        trust_remote_code=True,
    )
    
    # Проверяем max_position_embeddings модели и ограничиваем seq_len
    model_max_pos = getattr(model.config, "max_position_embeddings", max_seq_length)
    if max_seq_length > model_max_pos:
        logger.warning(
            f"⚠️ seq_len ({max_seq_length}) > model max_position_embeddings ({model_max_pos}). "
            f"Truncating to {model_max_pos} to avoid index errors."
        )
        max_seq_length = model_max_pos
    
    # === Добавляем LoRA адаптеры ===
    if use_lora:
        logger.info(f"🦥 Unsloth: Adding LoRA adapters (r={lora_r}, alpha={lora_alpha})")
        
        # Определяем target modules на основе архитектуры
        model = FastLanguageModel.get_peft_model(
            model,
            use_rslora=config.get('peft_variant')=='rslora',
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=config.get('lora_target_modules') or [
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ],
            bias="none",
            use_gradient_checkpointing="unsloth" if config.get('grad_checkpoint', True) else False,
            random_state=int(config.get("seed", 42)),
            max_seq_length=max_seq_length,
        )
    
    # Pad token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    metrics_logger.update(status="loading_dataset", trainable_params=sum(p.numel() for p in model.parameters() if p.requires_grad))
    
    # === Загрузка датасета ===
    data_path = config.get("data_path")
    if not data_path:
        raise ValueError("data_path required for SFT")
    
    # Определяем формат данных
    sft_columns = config.get("sft_columns", {})
    sft_template = config.get("sft_template", {})
    
    # Загружаем датасет
    if data_path.endswith((".json", ".jsonl")):
        dataset = load_dataset("json", data_files=data_path, split="train")
    else:
        # HuggingFace dataset
        dataset = load_dataset(data_path, split="train")
    
    # === Форматирование данных для SFT ===
    # Проверяем наличие chat_template
    use_chat_template = hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template
    if use_chat_template:
        logger.info("🦥 Using model's chat_template for formatting")
    else:
        logger.info("🦥 Using sft_template tags for formatting")
    
    def format_instruction(example):
        """Форматирует пример в instruction-response формат."""
        fmt = sft_columns.get("format", "instruct")
        
        if fmt == "chat":
            # Chat format с messages
            messages_col = sft_columns.get("messages_path") or sft_columns.get("messages", "messages")
            messages = example.get(messages_col, [])
            if not messages:
                return {"text": ""}
            
            # Получаем маппинг полей и ролей
            role_field = sft_columns.get("role_field", "role")
            content_field = sft_columns.get("content_field", "content")
            role_system = sft_columns.get("role_system", "system")
            role_user = sft_columns.get("role_user", "user")
            role_assistant = sft_columns.get("role_assistant", "assistant")
            default_system = sft_template.get("system", "You are a helpful assistant.")
            
            # Конвертируем в стандартный формат messages
            std_messages = []
            has_system = False
            
            for msg in messages:
                if not isinstance(msg, dict):
                    continue
                role_val = str(msg.get(role_field, ""))
                content_val = str(msg.get(content_field, ""))
                
                if role_val == role_system:
                    std_messages.append({"role": "system", "content": content_val})
                    has_system = True
                elif role_val == role_user:
                    std_messages.append({"role": "user", "content": content_val})
                elif role_val == role_assistant:
                    std_messages.append({"role": "assistant", "content": content_val})
            
            # Добавляем системное сообщение если его нет
            if not has_system:
                std_messages.insert(0, {"role": "system", "content": default_system})
            
            # Применяем chat template если есть
            if use_chat_template:
                try:
                    text = tokenizer.apply_chat_template(
                        std_messages,
                        tokenize=False,
                        add_generation_prompt=False,
                    )
                    return {"text": text}
                except Exception as e:
                    logger.warning(f"apply_chat_template failed: {e}")
            
            # Fallback к Qwen-style форматированию
            im_start = sft_template.get("im_start", "<|im_start|>")
            im_end = sft_template.get("im_end", "<|im_end|>")
            sep = sft_template.get("separator", "\n")
            
            text = ""
            for msg in std_messages:
                role = msg["role"]
                content = msg["content"]
                text += f"{im_start}{role}{sep}{content}{im_end}{sep}"
            
            return {"text": text}
        else:
            # Instruct format
            instr_col = sft_columns.get("instruction", "instruction")
            input_col = sft_columns.get("input", "input")
            output_col = sft_columns.get("output", "output")
            
            instruction = example.get(instr_col, "")
            inp = example.get(input_col, "")
            output = example.get(output_col, "")
            
            if not instruction and not output:
                return {"text": ""}
            
            # Шаблон
            system = sft_template.get("system", "You are a helpful assistant.")
            
            # Если есть chat_template — используем его для instruct тоже
            if use_chat_template:
                user_content = f"{instruction}\n\nInput: {inp}" if inp else instruction
                std_messages = [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user_content},
                    {"role": "assistant", "content": output}
                ]
                try:
                    text = tokenizer.apply_chat_template(
                        std_messages,
                        tokenize=False,
                        add_generation_prompt=False,
                    )
                    return {"text": text}
                except Exception:
                    pass  # Fallback below
            
            # Fallback к Qwen-style тегам
            im_start = sft_template.get("im_start", "<|im_start|>")
            im_end = sft_template.get("im_end", "<|im_end|>")
            sep = sft_template.get("separator", "\n")
            
            # System
            text = f"{im_start}system{sep}{system}{im_end}{sep}"
            # User
            user_content = f"{instruction}\n\nInput: {inp}" if inp else instruction
            text += f"{im_start}user{sep}{user_content}{im_end}{sep}"
            # Assistant
            text += f"{im_start}assistant{sep}{output}{im_end}"
            
            return {"text": text}
    
    # Применяем форматирование
    dataset = dataset.map(format_instruction, remove_columns=dataset.column_names)
    
    # Фильтруем пустые
    dataset = dataset.filter(lambda x: len(x.get("text", "")) > 0)
    
    logger.info(f"🦥 Dataset prepared: {len(dataset)} examples")
    
    metrics_logger.update(
        status="training",
        num_train_examples=len(dataset),
        backend="unsloth",
    )
    
    # === Training Arguments ===
    output_dir = Path(config.get("output_dir", "out/unsloth_sft"))
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Вычисляем шаги
    batch_size = config.get("batch_size", 4)
    gradient_accumulation = config.get("gradient_accumulation", 4)
    epochs = config.get("epochs", 1)
    max_steps = config.get("max_steps", -1)  # -1 = все эпохи
    
    training_options = dict(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        max_steps=max_steps if max_steps > 0 else -1,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation,
        learning_rate=config.get("learning_rate", 2e-4),
        weight_decay=config.get("weight_decay", 0.01),
        warmup_steps=config.get("warmup_steps", 100),
        lr_scheduler_type=('cosine_with_min_lr' if config.get('min_lr_ratio', 0) > 0 and config.get('lr_schedule', 'cosine') == 'cosine' else config.get('lr_schedule', 'cosine')),
        lr_scheduler_kwargs=({'min_lr_rate': config['min_lr_ratio']} if config.get('min_lr_ratio', 0) > 0 and config.get('lr_schedule', 'cosine') == 'cosine' else {}),
        logging_steps=config.get("log_every", 10),
        save_steps=config.get("save_every", 500),
        save_total_limit=3,
        bf16=mixed_precision == "bf16" and is_bfloat16_supported(),
        fp16=mixed_precision == "fp16",
        optim={'adamw': 'adamw_torch', 'adamw_8bit': 'adamw_8bit'}[config.get('optimizer', 'adamw')],
        seed=int(config.get("seed", 42)),
        max_grad_norm=config.get("max_grad_norm", 1.0),
        adam_beta1=config.get('betas', (0.9, 0.95))[0],
        adam_beta2=config.get('betas', (0.9, 0.95))[1],
        adam_epsilon=config.get('eps', 1e-8),
        report_to="none",  # Мы сами логируем
    )
    
    # === Создаём Trainer ===
    trainer = create_sft_trainer(SFTTrainer, TrainingArguments, training_options,
                                 model, tokenizer, dataset, max_seq_length)

    # === Callback для метрик ===
    from transformers import TrainerCallback
    
    class MetricsCallback(TrainerCallback):
        def __init__(self, metrics_logger, start_time):
            self.metrics_logger = metrics_logger
            self.start_time = start_time
        
        def on_train_begin(self, args, state, control, **kwargs):
            self.metrics_logger.update(total_steps=state.max_steps)

        def on_log(self, args, state, control, logs=None, **kwargs):
            if not logs or 'loss' not in logs or state.global_step <= 0:
                return

            step = state.global_step
            loss = logs.get("loss", 0.0)
            lr = logs.get("learning_rate", 0.0)
            
            # Время шага
            elapsed = time.time() - self.start_time
            samples_per_sec = (step * batch_size * gradient_accumulation) / max(1, elapsed)
            
            self.metrics_logger.log_step(
                step=step,
                loss=loss,
                lr=lr,
                samples_per_sec=samples_per_sec,
            )
        
        def on_save(self, args, state, control, **kwargs):
            ckpt_path = str(output_dir / f"checkpoint-{state.global_step}")
            self.metrics_logger.log_checkpoint(ckpt_path)
    
    trainer.add_callback(MetricsCallback(metrics_logger, time.time()))
    
    # === Запуск тренировки ===
    logger.info("🦥 Unsloth: Starting training...")
    start_time = time.time()
    
    # Unsloth train
    try:
        from unsloth import unsloth_train
        unsloth_train(trainer)
    except ImportError:
        # Fallback если unsloth_train недоступен
        trainer.train()
    
    total_time = time.time() - start_time
    
    # === Сохранение финальной модели ===
    metrics_logger.update(status="saving_model")
    
    final_dir = output_dir / "final_model"
    final_dir.mkdir(parents=True, exist_ok=True)
    
    # --- Устанавливаем chat_template перед сохранением ---
    # Приоритет: пользовательский chat_template > генерация из sft_template
    user_chat_template = config.get("chat_template")
    if user_chat_template:
        tokenizer.chat_template = user_chat_template
        logger.info("🦥 Using user-provided chat_template")
    elif config.get("sft_template"):
        tmpl = config["sft_template"]
        default_sys = tmpl.get("system", "You are a helpful assistant.")
        u_tag = tmpl.get("user_tag", "### User:")
        b_tag = tmpl.get("bot_tag", "### Assistant:")
        
        default_sys_escaped = default_sys.replace("'", "\\'")
        u_tag_escaped = u_tag.replace("'", "\\'")
        b_tag_escaped = b_tag.replace("'", "\\'")
        
        tokenizer.chat_template = (
            "{% if messages and messages[0]['role'] == 'system' %}"
            "{{ messages[0]['content'] }}\n\n"
            "{% else %}"
            f"{{{{ '{default_sys_escaped}' }}}}\n\n"
            "{% endif %}"
            "{% for message in messages %}"
            "{% if message['role'] == 'user' %}"
            f"{u_tag_escaped}\n{{{{ message['content'] }}}}\n\n"
            "{% elif message['role'] == 'assistant' %}"
            f"{b_tag_escaped}\n{{{{ message['content'] }}}}\n\n"
            "{% endif %}"
            "{% endfor %}"
            "{% if add_generation_prompt %}"
            f"{b_tag_escaped}\n"
            "{% endif %}"
        )
        logger.info(f"🦥 Generated chat_template from sft_template (user_tag='{u_tag}')")
    
    # Сохраняем LoRA адаптеры (если use_lora=True) или всю модель
    if use_lora:
        # Сохраняем только LoRA адаптеры
        model.save_pretrained(final_dir)
        tokenizer.save_pretrained(final_dir)
        logger.info(f"🦥 Saved LoRA adapters to {final_dir}")
        
        # Опционально: merge и сохранение полной модели
        if config.get("merge_lora", False):
            merged_dir = output_dir / "merged_model"
            merged_dir.mkdir(parents=True, exist_ok=True)
            
            # Merge LoRA в базовую модель
            model = model.merge_and_unload()
            model.save_pretrained(merged_dir)
            tokenizer.save_pretrained(merged_dir)
            logger.info(f"🦥 Saved merged model to {merged_dir}")
    else:
        # Full fine-tuning - сохраняем всё
        model.save_pretrained(final_dir)
        tokenizer.save_pretrained(final_dir)
        logger.info(f"🦥 Saved full model to {final_dir}")
    
    # === Финальные метрики ===
    hours, rem = divmod(total_time, 3600)
    minutes, seconds = divmod(rem, 60)
    duration_str = f"{int(hours):02}:{int(minutes):02}:{seconds:05.2f}"
    
    metrics_logger.update(
        status="completed",
        total_time_seconds=total_time,
        training_duration=duration_str,
        final_model_path=str(final_dir),
        backend="unsloth",
    )
    
    logger.info(f"🦥 Unsloth SFT completed in {duration_str}")
