#!/bin/bash
# STAGE 1: one-time environment setup. Run on a GPU-enabled login/visualization node
# (e.g. della-gpu) in an interactive shell, NOT inside a notebook.
# Check Princeton's PyTorch/Hugging Face knowledge-base pages for the current module
# name and CUDA index URL, and edit the two marked lines if they differ.
set -e
module load anaconda3/2026.7                 # EDIT: run `module avail anaconda3` for the current version
conda create --name qwen-env python=3.11 -y
conda activate qwen-env 2>/dev/null || source activate qwen-env
pip install --upgrade pip
pip install vllm                             # pulls a matching PyTorch build
pip install ipykernel                        # only if you will use Jupyter OnDemand

# keep the big model files out of your small home quota
export HF_HOME=/scratch/gpfs/$USER/hf_cache  # EDIT: use your group's scratch/project path
mkdir -p "$HF_HOME"
echo "export HF_HOME=$HF_HOME" >> ~/.bashrc

# pre-download the model once (login nodes have internet; compute nodes may not)
pip install "huggingface_hub[cli]"
huggingface-cli download Qwen/Qwen3-8B
echo "setup done"
