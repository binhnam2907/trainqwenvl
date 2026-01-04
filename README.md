# Qwen2.5-VL-3B Fine-tuning Pipeline

A complete Python-based fine-tuning pipeline for the **Qwen2.5-VL-3B-Instruct** vision-language model using QLoRA (4-bit quantization) with streaming data loading to prevent out-of-memory issues.

## Features

- **QLoRA (4-bit Quantization)**: Dramatically reduces VRAM usage with bitsandbytes
- **Streaming Data Loading**: Prevents OOM by not loading the entire dataset into RAM
- **Gradient Checkpointing**: Further reduces memory usage during training
- **YAML Configuration**: All parameters managed through a single config file
- **LoRA Fine-tuning**: Efficient parameter-efficient fine-tuning (r=16, alpha=32)
- **SFTTrainer**: Uses TRL's SFTTrainer for supervised fine-tuning
- **Custom Data Collator**: Properly handles vision-language tokens

## Requirements

- Python 3.10+
- CUDA 11.8+ (for GPU training)
- ~12GB VRAM minimum (with QLoRA and batch size 1)

## Installation

### Option A: Automatic Setup (Recommended)

Simply run the training script - it handles everything:

```bash
bash run_training.sh
```

### Option B: Manual Setup

#### 1. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate  # Linux/macOS
# or
venv\Scripts\activate     # Windows
```

#### 2. Install dependencies

```bash
pip install -r requirements.txt
```

#### 3. Install Flash Attention 2 (Optional but Recommended)

Flash Attention 2 significantly speeds up training and reduces memory usage:

```bash
pip install flash-attn --no-build-isolation
```

> **Note**: If Flash Attention 2 installation fails, you can change `attn_implementation` in `config.yaml` to `"sdpa"` or `"eager"`.

## Quick Start

### One-Command Training (Recommended)

The easiest way to run training on a CUDA server - handles everything automatically:

```bash
bash run_training.sh
```

This script will:
1. ✅ Check CUDA/GPU availability
2. ✅ Create and activate virtual environment
3. ✅ Install all dependencies (PyTorch + CUDA, requirements.txt)
4. ✅ Attempt Flash Attention 2 install (falls back to SDPA if fails)
5. ✅ Verify PyTorch CUDA setup
6. ✅ Run training with automatic logging

Logs are saved to `outputs/training_YYYYMMDD_HHMMSS.log`.

### Manual Training

If you prefer to run steps manually:

```bash
# Activate environment
source venv/bin/activate

# Run training
python train.py config.yaml
```

### Configuring GPU Selection

Edit `run_training.sh` to change which GPU to use:

```bash
# Line 24 in run_training.sh
export CUDA_VISIBLE_DEVICES=0      # Use GPU 0
export CUDA_VISIBLE_DEVICES=0,1    # Use GPU 0 and 1
export CUDA_VISIBLE_DEVICES=1      # Use GPU 1 only
```

### Multi-GPU Training with Accelerate

```bash
# Configure accelerate (first time only)
accelerate config

# Run training
accelerate launch train.py config.yaml
```

### Using Command Line Arguments

You can override config values via command line:

```bash
python train.py config.yaml \
    --learning_rate 1e-4 \
    --per_device_train_batch_size 2 \
    --max_steps 1000
```

## Configuration

Edit `config.yaml` to customize training parameters:

### Model Settings

```yaml
model_name_or_path: "Qwen/Qwen2.5-VL-3B-Instruct"
torch_dtype: "bfloat16"
attn_implementation: "flash_attention_2"
```

### LoRA Settings

```yaml
use_lora: true
lora_r: 16          # LoRA rank
lora_alpha: 32      # LoRA alpha (scaling)
lora_dropout: 0.05  # Regularization
```

### QLoRA (4-bit Quantization)

```yaml
use_4bit: true
bnb_4bit_compute_dtype: "bfloat16"
bnb_4bit_quant_type: "nf4"
bnb_4bit_use_double_quant: true
```

### Dataset Configuration

```yaml
dataset_name: "HuggingFaceM4/VQAv2"
streaming: true  # Enable streaming for large datasets
max_seq_length: 2048
```

### Training Hyperparameters

```yaml
learning_rate: 2.0e-4
per_device_train_batch_size: 1
gradient_accumulation_steps: 8
num_train_epochs: 1
gradient_checkpointing: true
```

## Supported Datasets

The pipeline supports any multimodal dataset with image-text pairs. Pre-configured for:

| Dataset | Description |
|---------|-------------|
| `HuggingFaceM4/VQAv2` | Visual Question Answering (default) |
| `liuhaotian/LLaVA-Instruct-150K` | Instruction-following data |
| `BAAI/DataOptim-LLaVA` | Optimized LLaVA training data |

### Using Custom Datasets

1. Update the column mappings in `config.yaml`:

```yaml
dataset_name: "your-username/your-dataset"
image_column: "image"        # Column containing PIL images
question_column: "question"  # Column containing questions/prompts
answer_column: "answer"      # Column containing target responses
```

2. For local datasets, use the path:

```yaml
dataset_name: "./path/to/local/dataset"
```

## Memory Optimization

If you encounter OOM errors, try these settings:

```yaml
# Reduce batch size
per_device_train_batch_size: 1

# Increase gradient accumulation
gradient_accumulation_steps: 16

# Enable all memory optimizations
gradient_checkpointing: true
use_4bit: true
bnb_4bit_use_double_quant: true

# Use memory-efficient optimizer
optim: "paged_adamw_8bit"

# Reduce sequence length
max_seq_length: 1024
```

## Output

The trained model and checkpoints are saved to `output_dir` (default: `./outputs/qwen2.5-vl-3b-finetuned`):

```
outputs/
├── checkpoint-500/
├── checkpoint-1000/
├── adapter_config.json      # LoRA configuration
├── adapter_model.safetensors # LoRA weights
├── processor_config.json
├── tokenizer.json
└── ...
```

## Loading the Fine-tuned Model

```python
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
from peft import PeftModel

# Load base model
base_model = Qwen2VLForConditionalGeneration.from_pretrained(
    "Qwen/Qwen2.5-VL-3B-Instruct",
    torch_dtype=torch.bfloat16,
    device_map="auto",
)

# Load LoRA adapter
model = PeftModel.from_pretrained(base_model, "./outputs/qwen2.5-vl-3b-finetuned")

# Load processor
processor = AutoProcessor.from_pretrained("./outputs/qwen2.5-vl-3b-finetuned")

# Inference
messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": "path/to/image.jpg"},
            {"type": "text", "text": "What is in this image?"},
        ],
    }
]

text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = processor(text=[text], images=[image], return_tensors="pt").to("cuda")
outputs = model.generate(**inputs, max_new_tokens=256)
response = processor.decode(outputs[0], skip_special_tokens=True)
```

## Merging LoRA Weights (Optional)

To create a standalone model without needing PEFT:

```python
from peft import PeftModel

# Load and merge
model = PeftModel.from_pretrained(base_model, "./outputs/qwen2.5-vl-3b-finetuned")
merged_model = model.merge_and_unload()

# Save merged model
merged_model.save_pretrained("./outputs/qwen2.5-vl-3b-merged")
```

## Monitoring Training

### TensorBoard

```bash
tensorboard --logdir ./outputs
```

### Weights & Biases

1. Install wandb: `pip install wandb`
2. Update config: `report_to: "wandb"`
3. Login: `wandb login`

## Troubleshooting

### Flash Attention 2 Installation Fails

```yaml
# Change in config.yaml
attn_implementation: "sdpa"  # or "eager"
```

### CUDA Out of Memory

- Reduce `per_device_train_batch_size` to 1
- Increase `gradient_accumulation_steps`
- Enable `gradient_checkpointing: true`
- Reduce `max_seq_length`

### Streaming Dataset Issues

If streaming causes issues:

```yaml
streaming: false  # Disable streaming (requires more RAM)
```

### BitsAndBytes Errors

Ensure you have CUDA toolkit installed:

```bash
# Check CUDA version
nvcc --version

# Reinstall bitsandbytes
pip uninstall bitsandbytes
pip install bitsandbytes --no-cache-dir
```

## Project Structure

```
trainqwenvl/
├── run_training.sh   # One-command training script (recommended)
├── train.py          # Main training script
├── config.yaml       # Configuration file
├── requirements.txt  # Python dependencies
├── README.md         # This file
└── outputs/          # Training outputs (created during training)
```

## License

This project is provided under the MIT License. The Qwen2.5-VL model is subject to its own license terms.

## Acknowledgments

- [Qwen Team](https://github.com/QwenLM/Qwen2-VL) for the Qwen2-VL models
- [Hugging Face](https://huggingface.co/) for transformers, peft, and trl
- [bitsandbytes](https://github.com/TimDettmers/bitsandbytes) for quantization support
