#!/bin/bash
# Full-corpus run: starts its own Qwen server on the GPU node, then runs run_full.py against it.
# Safe to submit several times in a chain: each job resumes where the last one stopped and exits at once when all is done.
#SBATCH --job-name=qwen-full
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=qwen-full-%j.log

RUN_DIR=/home/rg6905/YouNiCon
cd $RUN_DIR/qwen
if [ -f $RUN_DIR/llm_runs/full_DONE ]; then echo "already complete"; cat $RUN_DIR/llm_runs/full_DONE; exit 0; fi

module load anaconda3/2026.7
source activate qwen-env

export HF_HOME=/scratch/gpfs/JSHAPIRO/rg6905/hf_cache
export HF_HUB_OFFLINE=1
export XDG_CACHE_HOME=/scratch/gpfs/JSHAPIRO/rg6905/cache
export VLLM_CACHE_ROOT=$XDG_CACHE_HOME/vllm
export TRITON_CACHE_DIR=$XDG_CACHE_HOME/triton
export TORCHINDUCTOR_CACHE_DIR=$XDG_CACHE_HOME/inductor
mkdir -p $XDG_CACHE_HOME $VLLM_CACHE_ROOT $TRITON_CACHE_DIR $TORCHINDUCTOR_CACHE_DIR
export VLLM_USE_FLASHINFER_SAMPLER=0
CURAND_INC=$(python -c "import nvidia.curand, os; print(os.path.join(os.path.dirname(nvidia.curand.__file__), 'include'))" 2>/dev/null || true)
[ -n "$CURAND_INC" ] && export CPATH="$CURAND_INC:$CPATH"

PORT=$((20000 + SLURM_JOB_ID % 20000))        # own port, in case another job shares this node
vllm serve Qwen/Qwen3-8B --port $PORT --max-model-len 8192 \
  --gpu-memory-utilization 0.90 --max-num-seqs 128 > vllm-$SLURM_JOB_ID.log 2>&1 &
SERVER_PID=$!
trap "kill $SERVER_PID 2>/dev/null" EXIT

echo "waiting for the server (port $PORT)..."
UP=0
for i in $(seq 1 120); do                      # up to 20 minutes
  if curl -sf http://localhost:$PORT/v1/models > /dev/null; then UP=1; break; fi
  kill -0 $SERVER_PID 2>/dev/null || { echo "vLLM exited early, see vllm-$SLURM_JOB_ID.log"; exit 1; }
  sleep 10
done
[ $UP = 1 ] || { echo "server did not start in time"; exit 1; }
echo "server up after about $((i*10)) s"

echo "http://localhost:$PORT/v1" > endpoint_full_$SLURM_JOB_ID.txt
export ENDPOINT_FILE=$PWD/endpoint_full_$SLURM_JOB_ID.txt
export NOTEBOOK=$(ls $RUN_DIR/*LLM_classification*.ipynb $RUN_DIR/qwen/*LLM_classification*.ipynb 2>/dev/null | head -1)
export WORKERS=160 CHUNK=10000
python -u run_full.py
