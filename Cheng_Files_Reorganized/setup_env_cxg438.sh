#!/usr/bin/env bash
# CSDS 447 - Demo 3 serial GPU environment setup.
# Run ONCE from ~/447_demo2/: bash setup_env_cxg438.sh
# The SLURM scripts SOURCE this file for cache variables only; they do not reinstall packages.

# Fail early if course storage is inaccessible. Do not change the shell options when sourced.
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  set -euo pipefail
  umask 077
fi

COURSE_DIR="/mnt/vstor/courses/csds447/${USER:?USER is not set}"
VENV_DIR="$COURSE_DIR/.venv"
HF_CACHE_DIR="$COURSE_DIR/hf_cache"
CACHE_DIR="$COURSE_DIR/cache"

# Hugging Face: models, datasets, Xet files, assets, and saved token.
export HF_HOME="$HF_CACHE_DIR"
export HF_HUB_CACHE="$HF_CACHE_DIR/hub"
export HF_DATASETS_CACHE="$HF_CACHE_DIR/datasets"
export HF_XET_CACHE="$HF_CACHE_DIR/xet"
export HF_ASSETS_CACHE="$HF_CACHE_DIR/assets"
export HF_TOKEN_PATH="$HF_CACHE_DIR/token"

# All other common runtime/download/compilation caches go to course space.
export XDG_CACHE_HOME="$CACHE_DIR/xdg"
export PIP_CACHE_DIR="$CACHE_DIR/pip"
export UV_CACHE_DIR="$CACHE_DIR/uv"
export TORCH_HOME="$CACHE_DIR/torch"
export TORCH_EXTENSIONS_DIR="$CACHE_DIR/torch_extensions"
export TRITON_CACHE_DIR="$CACHE_DIR/triton"
export TORCHINDUCTOR_CACHE_DIR="$CACHE_DIR/torchinductor"
export CUDA_CACHE_PATH="$CACHE_DIR/cuda/ComputeCache"
export MPLCONFIGDIR="$CACHE_DIR/matplotlib"
export NUMBA_CACHE_DIR="$CACHE_DIR/numba"
export PYTHONPYCACHEPREFIX="$CACHE_DIR/pycache"
export TMPDIR="$CACHE_DIR/tmp"
export TMP="$TMPDIR"
export TEMP="$TMPDIR"

# Keep all experiment source files, CSV/Excel outputs, PNGs, and SLURM logs at HOME/447_demo2.
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

# Cache folders must exist BEFORE installing packages or importing libraries.
mkdir -p "$COURSE_DIR" "$HF_HOME" "$HF_HUB_CACHE" "$HF_DATASETS_CACHE" \
  "$HF_XET_CACHE" "$HF_ASSETS_CACHE" "$XDG_CACHE_HOME" "$PIP_CACHE_DIR" \
  "$UV_CACHE_DIR" "$TORCH_HOME" "$TORCH_EXTENSIONS_DIR" "$TRITON_CACHE_DIR" \
  "$TORCHINDUCTOR_CACHE_DIR" "$(dirname "$CUDA_CACHE_PATH")" \
  "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR" "$PYTHONPYCACHEPREFIX" "$TMPDIR"

# Load the Python module and its required shared libraries.
# This must happen even when the script is sourced.
module load Python/3.12.3-GCCcore-13.3.0

# When sourced, only configure the environment.
# Do not reinstall packages.
if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then
  return 0
fi

# This creates the output directory in HOME, not in course storage.
mkdir -p "$PROJECT_DIR/outputs"

echo "Project code / outputs: $PROJECT_DIR"
echo "Course storage:          $COURSE_DIR"
echo "Virtual environment:     $VENV_DIR"
echo "HF model/dataset cache:  $HF_CACHE_DIR"
echo "Other caches:            $CACHE_DIR"

module load Python/3.12.3-GCCcore-13.3.0

if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  echo "Creating course-storage virtual environment..."
  python3 -m venv "$VENV_DIR"
else
  echo "Reusing virtual environment: $VENV_DIR"
fi
source "$VENV_DIR/bin/activate"

python -m pip install --upgrade pip

# Match the cluster driver (CUDA 12.8); install torchvision for Gemma 4 processor.
python -m pip install --index-url https://download.pytorch.org/whl/cu128 \
  'torch==2.10.0' 'torchvision==0.25.0'

python -m pip install \
  'transformers>=5.10.1' accelerate bitsandbytes datasets huggingface_hub \
  pandas numpy matplotlib tqdm openpyxl sentencepiece protobuf

# Never embed a token in a .slurm file or echo it to a log.
# Hugging Face automatically reads the user-only file via HF_TOKEN_PATH.
if [[ -n "${HF_TOKEN:-}" ]]; then
  printf '%s' "$HF_TOKEN" > "$HF_TOKEN_PATH"
  chmod 600 "$HF_TOKEN_PATH"
  echo "Hugging Face token saved privately to course storage."
elif [[ -s "$HF_TOKEN_PATH" ]]; then
  echo "Existing Hugging Face token found in course storage."
elif [[ -t 0 ]]; then
  read -r -s -p 'Paste HF_TOKEN (hidden; Enter to skip): ' input_token
  echo
  if [[ -n "$input_token" ]]; then
    printf '%s' "$input_token" > "$HF_TOKEN_PATH"
    chmod 600 "$HF_TOKEN_PATH"
    echo "Hugging Face token saved privately to course storage."
  else
    echo "No token saved. Gated model downloads may fail."
  fi
  unset input_token
else
  echo "No token provided. Rerun interactively to save one."
fi

python - <<'PY'
import torch
import torchvision
import transformers
print('torch:', torch.__version__, 'CUDA build:', torch.version.cuda)
print('torchvision:', torchvision.__version__)
print('transformers:', transformers.__version__)
print('GPU check happens in the SLURM job, not on the login node.')
PY

echo 'Environment setup complete.'
echo "Run: cd \"$PROJECT_DIR\" && sbatch gemma_e2b_cxg438.slurm"
echo "Run: cd \"$PROJECT_DIR\" && sbatch gemma_e4b_cxg438.slurm"
