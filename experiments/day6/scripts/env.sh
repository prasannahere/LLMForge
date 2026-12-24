export PROJECT_ROOT=/workspace/llmforge

# Python environment
export VENV_PATH=/opt/llmforge-local

# Package installation cache
export UV_CACHE_DIR=/tmp/uv-cache

# Hugging Face model cache
export HF_HOME=/opt/huggingface
export HF_HUB_CACHE=/opt/huggingface/hub
export HF_XET_CACHE=/opt/huggingface/xet

# Compilation caches
export VLLM_CACHE_ROOT=/opt/vllm-cache
export TORCHINDUCTOR_CACHE_DIR=/opt/torchinductor
export TRITON_CACHE_DIR=/opt/triton-cache

# General application cache
export XDG_CACHE_HOME=/opt/.cache

# GPU
export CUDA_VISIBLE_DEVICES=0
