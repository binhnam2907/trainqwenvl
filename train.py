#!/usr/bin/env python3
"""
Fine-tuning pipeline for Qwen2.5-VL-3B-Instruct using QLoRA.
Supports streaming datasets for OOM prevention and gradient checkpointing.
"""

import os
import sys
import logging
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List
import yaml

import torch
from datasets import load_dataset, IterableDataset
from transformers import (
    AutoProcessor,
    Qwen2VLForConditionalGeneration,
    BitsAndBytesConfig,
    HfArgumentParser,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


@dataclass
class ModelArguments:
    """Arguments for model configuration."""

    model_name_or_path: str = field(
        default="Qwen/Qwen2.5-VL-3B-Instruct",
        metadata={"help": "Path to pretrained model or model identifier"},
    )
    trust_remote_code: bool = field(
        default=True,
        metadata={"help": "Whether to trust remote code"},
    )
    torch_dtype: str = field(
        default="bfloat16",
        metadata={"help": "Torch dtype (float16, bfloat16, float32)"},
    )
    attn_implementation: str = field(
        default="flash_attention_2",
        metadata={"help": "Attention implementation to use"},
    )


@dataclass
class LoraArguments:
    """Arguments for LoRA configuration."""

    use_lora: bool = field(
        default=True,
        metadata={"help": "Whether to use LoRA for fine-tuning"},
    )
    lora_r: int = field(
        default=16,
        metadata={"help": "LoRA attention dimension (rank)"},
    )
    lora_alpha: int = field(
        default=32,
        metadata={"help": "LoRA alpha parameter for scaling"},
    )
    lora_dropout: float = field(
        default=0.05,
        metadata={"help": "LoRA dropout probability"},
    )
    lora_target_modules: List[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        metadata={"help": "Target modules for LoRA"},
    )
    lora_bias: str = field(
        default="none",
        metadata={"help": "Bias type for LoRA (none, all, lora_only)"},
    )


@dataclass
class QuantizationArguments:
    """Arguments for quantization configuration."""

    use_4bit: bool = field(
        default=True,
        metadata={"help": "Whether to use 4-bit quantization (QLoRA)"},
    )
    bnb_4bit_compute_dtype: str = field(
        default="bfloat16",
        metadata={"help": "Compute dtype for 4-bit base models"},
    )
    bnb_4bit_quant_type: str = field(
        default="nf4",
        metadata={"help": "Quantization type (nf4 or fp4)"},
    )
    bnb_4bit_use_double_quant: bool = field(
        default=True,
        metadata={"help": "Whether to use double quantization"},
    )


@dataclass
class DataArguments:
    """Arguments for data configuration."""

    dataset_name: str = field(
        default="HuggingFaceM4/VQAv2",
        metadata={"help": "Name of the dataset to use"},
    )
    dataset_config: Optional[str] = field(
        default=None,
        metadata={"help": "Dataset configuration name"},
    )
    dataset_split: str = field(
        default="train",
        metadata={"help": "Dataset split to use"},
    )
    streaming: bool = field(
        default=True,
        metadata={"help": "Whether to use streaming mode"},
    )
    max_seq_length: int = field(
        default=2048,
        metadata={"help": "Maximum sequence length for tokenization"},
    )
    image_column: str = field(
        default="image",
        metadata={"help": "Column name for images in the dataset"},
    )
    question_column: str = field(
        default="question",
        metadata={"help": "Column name for questions in the dataset"},
    )
    answer_column: str = field(
        default="multiple_choice_answer",
        metadata={"help": "Column name for answers in the dataset"},
    )
    preprocessing_num_workers: int = field(
        default=4,
        metadata={"help": "Number of workers for data preprocessing"},
    )


@dataclass
class CustomTrainingArguments(TrainingArguments):
    """Extended training arguments."""

    output_dir: str = field(
        default="./outputs",
        metadata={"help": "Output directory for model checkpoints"},
    )
    num_train_epochs: float = field(
        default=1.0,
        metadata={"help": "Number of training epochs"},
    )
    per_device_train_batch_size: int = field(
        default=1,
        metadata={"help": "Batch size per device during training"},
    )
    gradient_accumulation_steps: int = field(
        default=8,
        metadata={"help": "Number of gradient accumulation steps"},
    )
    learning_rate: float = field(
        default=2e-4,
        metadata={"help": "Initial learning rate"},
    )
    weight_decay: float = field(
        default=0.01,
        metadata={"help": "Weight decay for AdamW optimizer"},
    )
    warmup_ratio: float = field(
        default=0.03,
        metadata={"help": "Warmup ratio for learning rate scheduler"},
    )
    lr_scheduler_type: str = field(
        default="cosine",
        metadata={"help": "Learning rate scheduler type"},
    )
    logging_steps: int = field(
        default=10,
        metadata={"help": "Logging frequency in steps"},
    )
    save_steps: int = field(
        default=500,
        metadata={"help": "Save checkpoint frequency in steps"},
    )
    save_total_limit: int = field(
        default=3,
        metadata={"help": "Maximum number of checkpoints to keep"},
    )
    gradient_checkpointing: bool = field(
        default=True,
        metadata={"help": "Enable gradient checkpointing"},
    )
    bf16: bool = field(
        default=True,
        metadata={"help": "Whether to use bf16 mixed precision"},
    )
    fp16: bool = field(
        default=False,
        metadata={"help": "Whether to use fp16 mixed precision"},
    )
    optim: str = field(
        default="paged_adamw_8bit",
        metadata={"help": "Optimizer to use"},
    )
    max_steps: int = field(
        default=-1,
        metadata={"help": "Maximum training steps (-1 for full epochs)"},
    )
    report_to: str = field(
        default="tensorboard",
        metadata={"help": "Reporting integration"},
    )
    dataloader_pin_memory: bool = field(
        default=False,
        metadata={"help": "Whether to pin memory in data loaders"},
    )
    remove_unused_columns: bool = field(
        default=False,
        metadata={"help": "Whether to remove unused columns"},
    )


def load_config_from_yaml(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config or {}


def get_torch_dtype(dtype_str: str) -> torch.dtype:
    """Convert string dtype to torch dtype."""
    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    return dtype_map.get(dtype_str, torch.bfloat16)


def create_quantization_config(
    quant_args: QuantizationArguments,
) -> Optional[BitsAndBytesConfig]:
    """Create BitsAndBytes quantization configuration for QLoRA."""
    if not quant_args.use_4bit:
        return None

    compute_dtype = get_torch_dtype(quant_args.bnb_4bit_compute_dtype)
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_quant_type=quant_args.bnb_4bit_quant_type,
        bnb_4bit_use_double_quant=quant_args.bnb_4bit_use_double_quant,
    )


def create_lora_config(lora_args: LoraArguments) -> LoraConfig:
    """Create LoRA configuration."""
    return LoraConfig(
        r=lora_args.lora_r,
        lora_alpha=lora_args.lora_alpha,
        lora_dropout=lora_args.lora_dropout,
        target_modules=lora_args.lora_target_modules,
        bias=lora_args.lora_bias,
        task_type="CAUSAL_LM",
    )


def load_model_and_processor(
    model_args: ModelArguments,
    quant_args: QuantizationArguments,
    lora_args: LoraArguments,
    training_args: CustomTrainingArguments,
):
    """Load model with quantization and apply LoRA."""
    logger.info(f"Loading model: {model_args.model_name_or_path}")

    # Create quantization config
    bnb_config = create_quantization_config(quant_args)

    # Load model
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        model_args.model_name_or_path,
        quantization_config=bnb_config,
        torch_dtype=get_torch_dtype(model_args.torch_dtype),
        trust_remote_code=model_args.trust_remote_code,
        attn_implementation=model_args.attn_implementation,
        device_map="auto",
    )

    # Load processor
    processor = AutoProcessor.from_pretrained(
        model_args.model_name_or_path,
        trust_remote_code=model_args.trust_remote_code,
    )

    # Set pad token
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    # Prepare model for k-bit training
    if quant_args.use_4bit:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=training_args.gradient_checkpointing,
        )

    # Apply LoRA
    if lora_args.use_lora:
        lora_config = create_lora_config(lora_args)
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

    # Enable gradient checkpointing
    if training_args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

    return model, processor


def format_vqa_example(
    example: Dict[str, Any], data_args: DataArguments
) -> Dict[str, Any]:
    """Format a VQA example into Qwen2-VL chat format."""
    image = example.get(data_args.image_column)
    question = example.get(data_args.question_column, "")
    answer = example.get(data_args.answer_column, "")

    # Handle multiple answers (VQAv2 format)
    if isinstance(answer, list):
        answer = answer[0] if answer else ""

    # Build conversation in Qwen2-VL format
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": question},
            ],
        },
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": str(answer)},
            ],
        },
    ]

    return {"messages": messages, "images": [image]}


class VLMDataCollator:
    """Custom data collator for vision-language models."""

    def __init__(self, processor, max_seq_length: int = 2048):
        self.processor = processor
        self.max_seq_length = max_seq_length

    def __call__(
        self, examples: List[Dict[str, Any]]
    ) -> Dict[str, torch.Tensor]:
        texts = []
        images_list = []

        for example in examples:
            messages = example.get("messages", [])
            images = example.get("images", [])

            # Apply chat template
            text = self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )
            texts.append(text)

            # Process images
            if images:
                # Extract image inputs for each message
                for msg in messages:
                    if isinstance(msg.get("content"), list):
                        for content_item in msg["content"]:
                            if content_item.get("type") == "image":
                                img = content_item.get("image")
                                if img is not None:
                                    images_list.append(img)

        # Process with processor
        try:
            if images_list:
                # Process text and images together
                batch = self.processor(
                    text=texts,
                    images=images_list,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=self.max_seq_length,
                )
            else:
                # Text only
                batch = self.processor(
                    text=texts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=self.max_seq_length,
                )
        except Exception as e:
            logger.warning(f"Error processing batch: {e}")
            # Return empty batch on error
            return {}

        # Create labels (shift input_ids for causal LM)
        labels = batch["input_ids"].clone()
        labels[labels == self.processor.tokenizer.pad_token_id] = -100
        batch["labels"] = labels

        return batch


def create_streaming_dataset(data_args: DataArguments) -> IterableDataset:
    """Create streaming dataset to prevent OOM issues."""
    logger.info(
        f"Loading dataset: {data_args.dataset_name} "
        f"(streaming={data_args.streaming})"
    )

    dataset = load_dataset(
        data_args.dataset_name,
        data_args.dataset_config,
        split=data_args.dataset_split,
        streaming=data_args.streaming,
        trust_remote_code=True,
    )

    # Map to VQA format
    def transform_example(example):
        return format_vqa_example(example, data_args)

    dataset = dataset.map(transform_example)

    # Shuffle for streaming dataset
    if data_args.streaming:
        dataset = dataset.shuffle(seed=42, buffer_size=1000)

    return dataset


def main():
    """Main training function."""
    # Parse arguments from command line and config file
    parser = HfArgumentParser(
        (
            ModelArguments,
            LoraArguments,
            QuantizationArguments,
            DataArguments,
            CustomTrainingArguments,
        )
    )

    # Check if config file is provided
    if len(sys.argv) == 2 and sys.argv[1].endswith(".yaml"):
        config_path = sys.argv[1]
        logger.info(f"Loading configuration from: {config_path}")
        config = load_config_from_yaml(config_path)

        # Flatten nested config
        flat_config = {}
        for section, values in config.items():
            if isinstance(values, dict):
                flat_config.update(values)
            else:
                flat_config[section] = values

        # Parse from dict
        (model_args, lora_args, quant_args, data_args, training_args) = (
            parser.parse_dict(flat_config)
        )
    else:
        # Parse from command line
        (model_args, lora_args, quant_args, data_args, training_args) = (
            parser.parse_args_into_dataclasses()
        )

    # Create output directory
    os.makedirs(training_args.output_dir, exist_ok=True)

    # Load model and processor
    model, processor = load_model_and_processor(
        model_args, quant_args, lora_args, training_args
    )

    # Create dataset
    train_dataset = create_streaming_dataset(data_args)

    # Create data collator
    data_collator = VLMDataCollator(
        processor=processor,
        max_seq_length=data_args.max_seq_length,
    )

    # Configure SFTTrainer with SFTConfig
    sft_config = SFTConfig(
        output_dir=training_args.output_dir,
        num_train_epochs=training_args.num_train_epochs,
        per_device_train_batch_size=training_args.per_device_train_batch_size,
        gradient_accumulation_steps=training_args.gradient_accumulation_steps,
        learning_rate=training_args.learning_rate,
        weight_decay=training_args.weight_decay,
        warmup_ratio=training_args.warmup_ratio,
        lr_scheduler_type=training_args.lr_scheduler_type,
        logging_steps=training_args.logging_steps,
        save_steps=training_args.save_steps,
        save_total_limit=training_args.save_total_limit,
        gradient_checkpointing=training_args.gradient_checkpointing,
        bf16=training_args.bf16,
        fp16=training_args.fp16,
        optim=training_args.optim,
        max_steps=training_args.max_steps,
        report_to=training_args.report_to,
        dataloader_pin_memory=training_args.dataloader_pin_memory,
        remove_unused_columns=training_args.remove_unused_columns,
        max_seq_length=data_args.max_seq_length,
        dataset_text_field=None,
        dataset_kwargs={"skip_prepare_dataset": True},
    )

    # Initialize trainer
    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_dataset,
        data_collator=data_collator,
        processing_class=processor.tokenizer,
    )

    # Train
    logger.info("Starting training...")
    trainer.train()

    # Save final model
    logger.info(f"Saving model to {training_args.output_dir}")
    trainer.save_model()
    processor.save_pretrained(training_args.output_dir)

    logger.info("Training completed successfully!")


if __name__ == "__main__":
    main()
