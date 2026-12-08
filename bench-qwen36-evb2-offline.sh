#!/usr/bin/env bash
# Qwen3.6 BF16 offline prefill and decode benchmarks on one EVB2 engine.
# Set EVB2_DEPLOY_DIR when running from a separate source checkout.
# ./bench-qwen36-evb2-offline.sh --case 4,512,1 --case 4,512,128
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "${EVB2_DEPLOY_DIR:-$script_dir}"

if [[ ! -x .venv/bin/python || ! -f lib/libomp.so ]]; then
    printf 'Set EVB2_DEPLOY_DIR to the EVB2 deployment containing .venv/bin/python and lib/libomp.so. Checked %s\n' "$PWD" >&2
    exit 1
fi

unset PYTHONPATH LD_PRELOAD RVV_CPU_LIBRARY RVV_MOE_ROUTER_LIBRARY
unset KMP_AFFINITY KMP_BLOCKTIME GOMP_CPU_AFFINITY GOMP_SPINCOUNT
unset OMP_PROC_BIND OMP_PLACES OMP_WAIT_POLICY

export LD_LIBRARY_PATH="$PWD/lib:$PWD/python/lib"
bench_site=$(.venv/bin/python -P -B -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$bench_site/torch/lib"
export LD_PRELOAD="$PWD/lib/libomp.so"

export VLLM_TARGET_DEVICE=cpu VLLM_CPU_OMP_THREADS_BIND=1-31
export OMP_NUM_THREADS=31 OPENBLAS_NUM_THREADS=1
export VLLM_HOST_IP=127.0.0.1 VLLM_NO_USAGE_STATS=1 VLLM_CACHE_ROOT="$PWD/vllm-cache"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false

export RVV_DECODER_LAYER=1 RVV_PACKED_GATE_CODEC=1 RVV_PACKED_DOWN_CODEC=1
export RVV_GDN_BLOCKED_STATE=1 RVV_MMAP_EXPERTS=1 RVV_HYBRID_CACHE_PROBE=1
export RVV_GDN_PREFILL_CHECKPOINT=1 RVV_LM_HEAD_CODEC=1

export VLLM_LOGGING_STREAM=ext://sys.stderr

summary=$(.venv/bin/python -P -B -u "$script_dir/bench-qwen36-evb2-offline.py" "$@")
printf '%s\n' "$summary"
