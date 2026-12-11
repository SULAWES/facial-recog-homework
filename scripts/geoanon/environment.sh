# Source in a bash shell on the compute host.
export HF_HOME=/root/autodl-tmp/.cache/huggingface
export TORCH_HOME=/root/autodl-tmp/.cache/torch
export PIP_CACHE_DIR=/root/autodl-tmp/.cache/pip
export XDG_CACHE_HOME=/root/autodl-tmp/.cache/xdg
export TMPDIR=/root/autodl-tmp/tmp
export MPLCONFIGDIR=/root/autodl-tmp/.cache/matplotlib
export TORCH_EXTENSIONS_DIR=/root/autodl-tmp/.cache/torch_extensions
export CUDA_HOME=/usr/local/cuda
export PATH="$CUDA_HOME/bin:$PATH"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
