#!/usr/bin/env bash
# Launch the installed RVV128 wheel with the Qwen3.6 EVB2 profile.
# Use EVB2_DEPLOY_DIR when launching from a separate source checkout.
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
deploy_dir=$(cd -- "${EVB2_DEPLOY_DIR:-$script_dir}" && pwd)
python="$deploy_dir/.venv/bin/python"
model_dir=${EVB2_MODEL_DIR:-"$HOME/models/Qwen3.6-35B-A3B-BF16"}

if [[ ! -x "$python" || ! -f "$deploy_dir/lib/libomp.so" ]]; then
    printf 'Set EVB2_DEPLOY_DIR to the EVB2 deployment containing .venv/bin/python and lib/libomp.so. Checked %s\n' "$deploy_dir" >&2
    exit 1
fi

unset PYTHONPATH LD_PRELOAD RVV_CPU_LIBRARY RVV_MOE_ROUTER_LIBRARY
unset KMP_AFFINITY KMP_BLOCKTIME GOMP_CPU_AFFINITY GOMP_SPINCOUNT
unset OMP_PROC_BIND OMP_PLACES OMP_WAIT_POLICY
export LD_LIBRARY_PATH="$deploy_dir/lib:$deploy_dir/python/lib"
site_packages=$("$python" -P -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$site_packages/torch/lib"
export LD_PRELOAD="$deploy_dir/lib/libomp.so"

export VLLM_TARGET_DEVICE=cpu VLLM_CPU_OMP_THREADS_BIND=1-31
export OMP_NUM_THREADS=31 OPENBLAS_NUM_THREADS=1
export VLLM_HOST_IP=127.0.0.1 VLLM_NO_USAGE_STATS=1
export VLLM_CACHE_ROOT="$deploy_dir/vllm-cache"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false

export RVV_DECODER_LAYER="${RVV_DECODER_LAYER:-1}"
export RVV_PACKED_GATE_CODEC="${RVV_PACKED_GATE_CODEC:-1}"
export RVV_PACKED_DOWN_CODEC="${RVV_PACKED_DOWN_CODEC:-1}"
export RVV_GDN_BLOCKED_STATE="${RVV_GDN_BLOCKED_STATE:-1}"
export RVV_MMAP_EXPERTS="${RVV_MMAP_EXPERTS:-1}"
export RVV_HYBRID_CACHE_PROBE="${RVV_HYBRID_CACHE_PROBE:-1}"
export RVV_GDN_PREFILL_CHECKPOINT="${RVV_GDN_PREFILL_CHECKPOINT:-1}"
export RVV_LM_HEAD_CODEC="${RVV_LM_HEAD_CODEC:-1}"

# -P keeps the source checkout from shadowing the installed wheel.
exec "$python" -P -B -m vllm.entrypoints.cli.main serve "$model_dir" \
    --config "$script_dir/qwen36-evb2.yaml" "$@"
