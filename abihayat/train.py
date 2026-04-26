# -*- coding: utf-8 -*-
"""
abihayat.train
──────────────
Unsloth + LoRA ile Llama-3 70B fine-tune.
"""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class TrainConfig:
    # Model
    model_name:     str  = "unsloth/llama-3-70b-bnb-4bit"
    max_seq_length: int  = 2048
    load_in_4bit:   bool = True

    # LoRA
    lora_r:       int  = 16
    lora_alpha:   int  = 16
    lora_dropout: float = 0.0
    target_modules: list[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ])

    # Eğitim
    per_device_train_batch_size: int   = 2
    gradient_accumulation_steps: int   = 16
    warmup_steps:                int   = 10
    max_steps:                   int   = 150
    learning_rate:               float = 2e-5
    weight_decay:                float = 0.01
    lr_scheduler_type:           str   = "cosine"
    seed:                        int   = 3407
    output_dir:                  str   = "outputs"

    # Prompt
    sys_prompt: str = "Sen samimi bir arkadaşsın."


def load_model(cfg: TrainConfig):
    """Modeli ve tokenizer'ı yükler, LoRA katmanlarını ekler."""
    from unsloth import FastLanguageModel
    from unsloth.chat_templates import get_chat_template

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name     = cfg.model_name,
        max_seq_length = cfg.max_seq_length,
        dtype          = None,
        load_in_4bit   = cfg.load_in_4bit,
    )

    tokenizer = get_chat_template(
        tokenizer,
        chat_template = "llama-3",
        mapping = {
            "role": "role", "content": "content",
            "user": "user", "assistant": "assistant",
        },
    )
    tokenizer.pad_token    = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = FastLanguageModel.get_peft_model(
        model,
        r                          = cfg.lora_r,
        target_modules             = cfg.target_modules,
        lora_alpha                 = cfg.lora_alpha,
        lora_dropout               = cfg.lora_dropout,
        bias                       = "none",
        use_gradient_checkpointing = "unsloth",
        random_state               = cfg.seed,
    )

    return model, tokenizer


def train(
    dataset_path: str | Path,
    cfg: TrainConfig | None = None,
):
    """
    Dataset'i yükler ve modeli fine-tune eder.

    Args:
        dataset_path: JSONL dataset dosyasının yolu.
        cfg:          Eğitim konfigürasyonu. None ise varsayılan kullanılır.

    Returns:
        (model, tokenizer) — inference için hazır.
    """
    from datasets import load_dataset
    from trl import SFTTrainer
    from transformers import TrainingArguments

    if cfg is None:
        cfg = TrainConfig()

    model, tokenizer = load_model(cfg)

    def _format(examples):
        texts = []
        for messages in examples["messages"]:
            text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
            )
            texts.append(text)
        return {"text": texts}

    dataset = load_dataset(
        "json",
        data_files={"train": str(dataset_path)},
        split="train",
    )
    dataset = dataset.map(_format, batched=True)

    trainer = SFTTrainer(
        model              = model,
        tokenizer          = tokenizer,
        train_dataset      = dataset,
        dataset_text_field = "text",
        max_seq_length     = cfg.max_seq_length,
        args = TrainingArguments(
            per_device_train_batch_size  = cfg.per_device_train_batch_size,
            gradient_accumulation_steps  = cfg.gradient_accumulation_steps,
            warmup_steps                 = cfg.warmup_steps,
            max_steps                    = cfg.max_steps,
            learning_rate                = cfg.learning_rate,
            bf16                         = True,
            logging_steps                = 1,
            optim                        = "adamw_8bit",
            weight_decay                 = cfg.weight_decay,
            lr_scheduler_type            = cfg.lr_scheduler_type,
            seed                         = cfg.seed,
            output_dir                   = cfg.output_dir,
        ),
    )

    trainer.train()
    print("✅ Eğitim tamamlandı!")
    return model, tokenizer
