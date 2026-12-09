#!/usr/bin/env bash
set -euo pipefail
# Run from the monorepo root:
#   ./scripts/training/train_polish_fast_preview.sh [config.yaml] [--cache-dir PATH] [--teacher-lora PATH]
#   ./scripts/training/train_polish_fast_preview.sh training/configs/cfm_distill_qwen_image21.yaml --eval-only

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

PYTHON_CMD="python3"
for venv_candidate in "/opt/krivex-venv" "$ROOT/.venv" "$ROOT/.venv-forge"; do
    if [[ -x "${venv_candidate}/bin/python" ]]; then
        PYTHON_CMD="${venv_candidate}/bin/python"
        break
    fi
done

export PYTHONPATH="$ROOT/training/src:$ROOT/inference/src${PYTHONPATH:+:$PYTHONPATH}"

CONFIG="training/configs/cfm_distill_qwen_image21.yaml"
if [[ $# -ge 1 && ! "$1" =~ ^-- ]]; then
    CONFIG="$1"
    shift
fi

if [[ ! -f "$CONFIG" ]]; then
    echo -e "\033[1;31mError: Config $CONFIG not found.\033[0m"
    exit 1
fi

EVAL_ONLY=0
EXTRA_ARGS=()
for arg in "$@"; do
    if [[ "$arg" == "--eval-only" ]]; then
        EVAL_ONLY=1
    else
        EXTRA_ARGS+=("$arg")
    fi
done

OUTPUT_DIR="${OUTPUT_DIR:-./checkpoints/qwen_image21_cfm_fast}"
CACHE_DIR="${CACHE_DIR:-./data/qwen_cache}"

if [[ -n "${HF_HOME:-}" ]]; then
    export HF_HOME
elif [[ -d "$HOME/.cache/huggingface" ]]; then
    export HF_HOME="$HOME/.cache/huggingface"
fi

echo -e "\033[1;32mLaunching Phase 4: Consistency Flow Matching (CFM) Distillation\033[0m"
echo -e "\033[1;34mConfig: $CONFIG\033[0m"
echo -e "\033[1;34mTarget: Tier.POLISH_FAST (6-step real-time preview, ~0.9s on A6000)\033[0m"

if [[ "$EVAL_ONLY" -eq 0 ]]; then
    if ss -ltn 2>/dev/null | grep -q ':8000 '; then
        echo -e "\033[1;31mERROR: Port 8000 is bound (likely vLLM GPU service). Stop vLLM before launching GPU distillation.\033[0m" >&2
        exit 1
    fi
    if [[ ! -f "$CACHE_DIR/shard_index.json" ]]; then
        echo -e "\033[1;31mERROR: Missing $CACHE_DIR/shard_index.json. Precompute SFT shards first or pass --eval-only.\033[0m" >&2
        exit 1
    fi
    "$PYTHON_CMD" -m krivex_training.polish.train_cfm_distill \
        --config "$CONFIG" \
        --cache-dir "$CACHE_DIR" \
        --output-dir "$OUTPUT_DIR" \
        "${EXTRA_ARGS[@]}"
fi

"$PYTHON_CMD" scripts/training/compare_cfm_steps.py \
    --config "$CONFIG" \
    --output-dir "$OUTPUT_DIR" \
    --receipt-path "${OUTPUT_DIR}/distillation_receipt.json" \
    --checkpoint "${OUTPUT_DIR}" \
    --selected-steps 6

echo -e "\033[1;32mDone. Distillation receipt at ${OUTPUT_DIR}/distillation_receipt.json.\033[0m"
echo -e "\033[1;33mUse it: export KRIVEX_POLISH_FAST_LORA_PATH=${OUTPUT_DIR}\033[0m"
