#!/bin/bash
# STAGE 2: start a Qwen server on a GPU node.
# Upload this file to your home folder on Della (/home/rg6905), then run:
#     cd ~ && sbatch 2_serve_qwen.sbatch
# The server address is written to ~/endpoint.txt when the job starts.
#SBATCH --job-name=qwen-serve
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=qwen-serve-%j.log

module load anaconda3/2026.7        # change only if you used a different module for the environment
source activate qwen-env

export HF_HOME=/scratch/gpfs/JSHAPIRO/rg6905/hf_cache
export HF_HUB_OFFLINE=1
export XDG_CACHE_HOME=/scratch/gpfs/JSHAPIRO/rg6905/cache
export VLLM_CACHE_ROOT=$XDG_CACHE_HOME/vllm
export TRITON_CACHE_DIR=$XDG_CACHE_HOME/triton
export TORCHINDUCTOR_CACHE_DIR=$XDG_CACHE_HOME/inductor
mkdir -p $XDG_CACHE_HOME $VLLM_CACHE_ROOT $TRITON_CACHE_DIR $TORCHINDUCTOR_CACHE_DIR

# Fix for "curand.h: No such file": skip FlashInfer's JIT-compiled sampler (no effect on results at temperature 0)
export VLLM_USE_FLASHINFER_SAMPLER=0
# Backup: point the compiler at the curand headers that ship with PyTorch's CUDA packages, if present
CURAND_INC=$(python -c "import nvidia.curand, os; print(os.path.join(os.path.dirname(nvidia.curand.__file__), 'include'))" 2>/dev/null || true)
[ -n "$CURAND_INC" ] && export CPATH="$CURAND_INC:$CPATH"

echo "http://$(hostname):8000/v1" > $SLURM_SUBMIT_DIR/endpoint.txt
echo "serving Qwen/Qwen3-8B at $(cat $SLURM_SUBMIT_DIR/endpoint.txt)"

vllm serve Qwen/Qwen3-8B --port 8000 --max-model-len 8192 \
  --gpu-memory-utilization 0.90 --max-num-seqs 128
