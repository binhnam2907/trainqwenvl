#!/bin/bash
# =============================================================================
# Qwen2.5-VL-3B Fine-tuning Training Script
# =============================================================================
# Usage: bash run_training.sh
# =============================================================================

set -e  # Exit on error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}  Qwen2.5-VL-3B Fine-tuning Pipeline   ${NC}"
echo -e "${BLUE}========================================${NC}"

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${SCRIPT_DIR}/venv"
CONFIG_FILE="${SCRIPT_DIR}/config.yaml"
REQUIREMENTS_FILE="${SCRIPT_DIR}/requirements.txt"

# Set CUDA device (modify as needed)
export CUDA_VISIBLE_DEVICES=0

# Disable tokenizers parallelism warning
export TOKENIZERS_PARALLELISM=false

# Enable TF32 for faster training on Ampere+ GPUs
export NVIDIA_TF32_OVERRIDE=1

# -----------------------------------------------------------------------------
# Check CUDA availability
# -----------------------------------------------------------------------------
echo -e "\n${YELLOW}[1/6] Checking CUDA availability...${NC}"

if command -v nvidia-smi &> /dev/null; then
    echo -e "${GREEN}✓ NVIDIA driver found${NC}"
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
else
    echo -e "${RED}✗ nvidia-smi not found. Please install NVIDIA drivers.${NC}"
    exit 1
fi

# Check CUDA toolkit
if command -v nvcc &> /dev/null; then
    CUDA_VERSION=$(nvcc --version | grep "release" | sed 's/.*release //' | sed 's/,.*//')
    echo -e "${GREEN}✓ CUDA Toolkit version: ${CUDA_VERSION}${NC}"
else
    echo -e "${YELLOW}! nvcc not found (CUDA toolkit may not be in PATH)${NC}"
fi

# -----------------------------------------------------------------------------
# Setup Python virtual environment
# -----------------------------------------------------------------------------
echo -e "\n${YELLOW}[2/6] Setting up Python environment...${NC}"

# Check Python version
PYTHON_CMD="python3"
if ! command -v python3 &> /dev/null; then
    PYTHON_CMD="python"
fi

PYTHON_VERSION=$($PYTHON_CMD --version 2>&1 | cut -d' ' -f2)
echo -e "${GREEN}✓ Python version: ${PYTHON_VERSION}${NC}"

# Create virtual environment if it doesn't exist
if [ ! -d "$VENV_DIR" ]; then
    echo "Creating virtual environment..."
    $PYTHON_CMD -m venv "$VENV_DIR"
    echo -e "${GREEN}✓ Virtual environment created${NC}"
else
    echo -e "${GREEN}✓ Virtual environment already exists${NC}"
fi

# Activate virtual environment
source "${VENV_DIR}/bin/activate"
echo -e "${GREEN}✓ Virtual environment activated${NC}"

# -----------------------------------------------------------------------------
# Install dependencies
# -----------------------------------------------------------------------------
echo -e "\n${YELLOW}[3/6] Installing dependencies...${NC}"

# Upgrade pip
pip install --upgrade pip -q

# Install PyTorch with CUDA support (if not already installed)
if ! python -c "import torch; print(torch.cuda.is_available())" 2>/dev/null | grep -q "True"; then
    echo "Installing PyTorch with CUDA support..."
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121 -q
fi

# Install requirements
if [ -f "$REQUIREMENTS_FILE" ]; then
    echo "Installing requirements from requirements.txt..."
    pip install -r "$REQUIREMENTS_FILE" -q
    echo -e "${GREEN}✓ Requirements installed${NC}"
else
    echo -e "${RED}✗ requirements.txt not found${NC}"
    exit 1
fi

# Try to install flash-attn (optional, may fail on some systems)
echo "Attempting to install Flash Attention 2 (optional)..."
if pip install flash-attn --no-build-isolation -q 2>/dev/null; then
    echo -e "${GREEN}✓ Flash Attention 2 installed${NC}"
else
    echo -e "${YELLOW}! Flash Attention 2 installation failed (will use SDPA instead)${NC}"
    # Update config to use sdpa instead of flash_attention_2
    if [ -f "$CONFIG_FILE" ]; then
        sed -i.bak 's/attn_implementation: "flash_attention_2"/attn_implementation: "sdpa"/' "$CONFIG_FILE"
        echo -e "${YELLOW}! Updated config to use SDPA attention${NC}"
    fi
fi

# -----------------------------------------------------------------------------
# Verify CUDA in PyTorch
# -----------------------------------------------------------------------------
echo -e "\n${YELLOW}[4/6] Verifying PyTorch CUDA setup...${NC}"

python << 'EOF'
import torch
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA version: {torch.version.cuda}")
    print(f"GPU count: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        print(f"  GPU {i}: {props.name} ({props.total_memory / 1024**3:.1f} GB)")
else:
    print("WARNING: CUDA not available in PyTorch!")
    exit(1)
EOF

if [ $? -ne 0 ]; then
    echo -e "${RED}✗ PyTorch CUDA verification failed${NC}"
    exit 1
fi
echo -e "${GREEN}✓ PyTorch CUDA setup verified${NC}"

# -----------------------------------------------------------------------------
# Check configuration file
# -----------------------------------------------------------------------------
echo -e "\n${YELLOW}[5/6] Checking configuration...${NC}"

if [ -f "$CONFIG_FILE" ]; then
    echo -e "${GREEN}✓ Configuration file found: ${CONFIG_FILE}${NC}"
else
    echo -e "${RED}✗ Configuration file not found: ${CONFIG_FILE}${NC}"
    exit 1
fi

# Display key settings
echo "Key training settings:"
grep -E "^(model_name_or_path|lora_r|lora_alpha|learning_rate|per_device_train_batch_size|gradient_accumulation_steps|use_4bit):" "$CONFIG_FILE" | head -10

# -----------------------------------------------------------------------------
# Run training
# -----------------------------------------------------------------------------
echo -e "\n${YELLOW}[6/6] Starting training...${NC}"
echo -e "${BLUE}========================================${NC}"

# Create output directory
mkdir -p "${SCRIPT_DIR}/outputs"

# Set up logging
LOG_FILE="${SCRIPT_DIR}/outputs/training_$(date +%Y%m%d_%H%M%S).log"
echo "Logging to: ${LOG_FILE}"

# Run training with unbuffered output
PYTHONUNBUFFERED=1 python "${SCRIPT_DIR}/train.py" "$CONFIG_FILE" 2>&1 | tee "$LOG_FILE"

# Check training result
if [ ${PIPESTATUS[0]} -eq 0 ]; then
    echo -e "\n${GREEN}========================================${NC}"
    echo -e "${GREEN}  Training completed successfully!      ${NC}"
    echo -e "${GREEN}========================================${NC}"
    echo -e "Model saved to: ${SCRIPT_DIR}/outputs/"
    echo -e "Training log: ${LOG_FILE}"
else
    echo -e "\n${RED}========================================${NC}"
    echo -e "${RED}  Training failed!                      ${NC}"
    echo -e "${RED}========================================${NC}"
    echo -e "Check the log file: ${LOG_FILE}"
    exit 1
fi

