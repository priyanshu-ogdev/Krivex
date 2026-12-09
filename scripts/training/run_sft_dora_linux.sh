#!/usr/bin/env bash
# End-to-end Linux / WSL2 NVMe-accelerated SFT DoRA pipeline for Qwen-Image-2.1:
#   1. Stages ./data and ./checkpoints onto native Linux ext4 (/opt/krivex-work) when
#      the repo lives on a slow Windows /mnt/<drive> 9p mount.
#   2. Syncs Stage 12 export (polish_qwen_image21) -> ./data/polish_qwen_image21_pairs.
#   3. Precomputes batched VAE latents + Qwen3-VL embeddings -> ./data/qwen_cache.
#   4. Launches preflight-verified SFT DoRA training (FlexAttn + rsLoRA + LoRA+ + EMA).
#
# Usage:
#   ./scripts/training/run_sft_dora_linux.sh [config.yaml] [--dry-run] [--force-sync] [--resume-latest]

set -euo pipefail

CONFIG="training/configs/polish_qwen_image21_lora_a6000_max.yaml"
DRY_RUN=0
FORCE_SYNC=0
EXTRA_ARGS=()

for arg in "$@"; do
    case "$arg" in
        --dry-run)
            DRY_RUN=1
            EXTRA_ARGS+=("--dry-run")
            ;;
        --force-sync)
            FORCE_SYNC=1
            ;;
        --resume-latest)
            EXTRA_ARGS+=("--resume_from_checkpoint" "latest")
            ;;
        *.yaml|*.yml)
            CONFIG="$arg"
            ;;
        *)
            EXTRA_ARGS+=("$arg")
            ;;
    esac
done

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

for venv_candidate in "/opt/krivex-venv" "$ROOT/.venv" "$ROOT/.venv-forge"; do
    if [ -f "$venv_candidate/bin/activate" ]; then
        # shellcheck disable=SC1090
        source "$venv_candidate/bin/activate"
        break
    fi
done

PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 || command -v python)}"
export PYTHONPATH="$ROOT/training/src:$ROOT/data-forge/src:$ROOT/inference/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export DATA_ROOT="${DATA_ROOT:-$ROOT/data_krivex}"
WORK_ROOT="${KRIVEX_LINUX_WORK_DIR:-/opt/krivex-work}"
if [ -d /usr/local/cuda ]; then
    export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
    export CUDA_PATH="${CUDA_PATH:-/usr/local/cuda}"
fi
if [ -z "${HF_HOME:-}" ]; then
    for hf_cand in "$HOME/.cache/huggingface" /mnt/c/Users/*/.cache/huggingface; do
        if compgen -G "$hf_cand/hub/models--Qwen--Qwen-Image-2.1/snapshots/*/transformer" >/dev/null; then
            export HF_HOME="$hf_cand"
            break
        fi
    done
fi

# Guard against launching while vLLM still occupies port 8000 / 46 GB VRAM
if [ "$DRY_RUN" -eq 0 ]; then
    if "$PYTHON_BIN" -c "import socket; s=socket.socket(); rc=s.connect_ex(('127.0.0.1', 8000)); s.close(); raise SystemExit(0 if rc != 0 else 1)"; then
        :
    else
        echo "[ERROR] Port 8000 (vLLM) is still active. Stop or let Data-Forge finish Stage 10/12 first to avoid OOM." >&2
        exit 1
    fi
fi

# When running from a Windows /mnt/* 9p mount, map ./data and ./checkpoints onto native ext4 NVMe
if [[ "$ROOT" == /mnt/* ]] && [ "$DRY_RUN" -eq 0 ]; then
    mkdir -p "$WORK_ROOT/data" "$WORK_ROOT/checkpoints"
    for dir_name in data checkpoints; do
        target="$ROOT/$dir_name"
        dest="$WORK_ROOT/$dir_name"
        if [ -L "$target" ]; then
            continue
        elif [ ! -e "$target" ]; then
            ln -s "$dest" "$target"
            echo "[Linux Storage] Linked ./$dir_name -> $dest (native ext4 NVMe)"
        elif [ -d "$target" ] && [ -z "$(ls -A "$target" 2>/dev/null)" ]; then
            rmdir "$target"
            ln -s "$dest" "$target"
            echo "[Linux Storage] Migrated empty ./$dir_name -> $dest (native ext4 NVMe)"
        else
            echo "[Linux Storage] Keeping existing non-empty $target"
        fi
    done
fi

readarray -t CFG_VALS < <("$PYTHON_BIN" - "$CONFIG" <<'PYEOF'
import sys, yaml
from pathlib import Path
cfg = yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8"))
print(cfg["dataset_name"])
print(cfg.get("cache_dir", "./data/qwen_cache"))
print(cfg.get("aspect_ratio_buckets", ""))
print(str(bool(cfg.get("center_crop", True))).lower())
print(cfg.get("diffusers_dir", "./third_party/diffusers"))
print(cfg["pretrained_model_name_or_path"])
print(cfg["pretrained_model_revision"])
print(int(cfg.get("general_replay_cap") or 0))
print(str(bool(cfg.get("general_replay_prefer_faces", True))).lower())
PYEOF
)

DATASET_DIR="${CFG_VALS[0]}"
CACHE_DIR="${CFG_VALS[1]}"
BUCKETS="${CFG_VALS[2]}"
CENTER_CROP="${CFG_VALS[3]}"
DIFFUSERS_DIR="${CFG_VALS[4]}"
MODEL_ID="${CFG_VALS[5]}"
REVISION="${CFG_VALS[6]}"
REPLAY_CAP="${CFG_VALS[7]}"
REPLAY_FACES="${CFG_VALS[8]}"

echo "================================================================================"
echo " Krivex Linux SFT DoRA Pipeline"
echo " Config     : $CONFIG"
echo " DATA_ROOT  : $DATA_ROOT"
echo " Dataset    : $DATASET_DIR"
echo " NVMe Cache : $CACHE_DIR"
echo "================================================================================"

if [ "$DRY_RUN" -eq 1 ]; then
    echo "[Dry Run] Checking readiness and trainer contract..."
    "$PYTHON_BIN" "$ROOT/scripts/data-forge/sync_to_training.py" --data-root "$DATA_ROOT" --polish --no-dpo --no-sketch-256 --no-sketch-512 --check-only || true
    "$PYTHON_BIN" -m krivex_training.polish.train_preflight "$CONFIG" --dry-run
    exit 0
fi

# Step 1: Sync Stage 12 export into split-isolated Parquet dataset
RECEIPT_FILE="$DATASET_DIR/dataset_receipt.json"
if [ "$FORCE_SYNC" -eq 1 ] || [ ! -f "$RECEIPT_FILE" ]; then
    echo "[1/3] Syncing Data-Forge Stage 12 Qwen pairs -> $DATASET_DIR..."
    "$PYTHON_BIN" "$ROOT/scripts/data-forge/sync_to_training.py" \
        --data-root "$DATA_ROOT" \
        --target-dir "$ROOT/data" \
        --polish --no-dpo --no-sketch-256 --no-sketch-512
else
    echo "[1/3] Verified existing dataset receipt: $RECEIPT_FILE"
fi

# Step 2: Batched NVMe shard precomputation (VAE + Qwen3-VL embeddings)
CROP_FLAG="--center-crop"
if [ "$CENTER_CROP" != "true" ]; then
    CROP_FLAG="--no-center-crop"
fi
S08_LATENTS_DIR="$DATA_ROOT/processed/latents_qwen"
REUSE_ARGS=()
if [ -d "$S08_LATENTS_DIR" ]; then
    REUSE_ARGS=("--reuse-s08-latents-dir" "$S08_LATENTS_DIR")
fi
MANIFEST_DB="$DATA_ROOT/manifests/manifest.db"
if [ -f "$MANIFEST_DB" ]; then
    REUSE_ARGS+=("--manifest-db" "$MANIFEST_DB")
fi
PREF_DIR="$DATA_ROOT/preference_pairs"
if [ -d "$PREF_DIR" ] && [ "$REPLAY_CAP" -gt 0 ]; then
    REUSE_ARGS+=("--preference-dir" "$PREF_DIR" "--general-replay-cap" "$REPLAY_CAP")
    if [ "$REPLAY_FACES" != "true" ]; then
        REUSE_ARGS+=("--no-general-replay-prefer-faces")
    fi
fi

echo "[2/3] Precomputing NVMe shards -> $CACHE_DIR (resumable)..."
"$PYTHON_BIN" -m krivex_training.polish.precompute_qwen_shards \
    --dataset-dir "$DATASET_DIR" \
    --cache-dir "$CACHE_DIR" \
    --diffusers-dir "$DIFFUSERS_DIR" \
    --model-id "$MODEL_ID" \
    --revision "$REVISION" \
    --aspect-ratio-buckets "$BUCKETS" \
    "$CROP_FLAG" \
    --vae-batch-size 8 \
    --text-batch-size 8 \
    "${REUSE_ARGS[@]}"

# Step 3: Preflight + Accelerated SFT DoRA Training
echo "[3/3] Launching SFT DoRA training..."
exec bash "$ROOT/scripts/training/train_polish_default_lora.sh" "$CONFIG" "${EXTRA_ARGS[@]}"
