#!/usr/bin/env bash
# Stage 2 Linux / WSL2 Post-SFT Verifiable DiffusionNFT Alignment Launcher
set -euo pipefail

CONFIG="${1:-training/configs/polish_qwen_image21_nft.yaml}"
shift || true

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
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-max_split_size_mb:512}"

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

if "$PYTHON_BIN" -c "import socket; s=socket.socket(); rc=s.connect_ex(('127.0.0.1', 8000)); s.close(); raise SystemExit(0 if rc != 0 else 1)"; then
    :
else
    echo "[ERROR] Port 8000 (vLLM) is active. Stop vLLM before GPU training." >&2
    exit 1
fi

readarray -t NFT_FLAGS < <("$PYTHON_BIN" - "$CONFIG" <<'PYEOF'
import sys, yaml
from pathlib import Path

cfg = yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8"))
base = Path(str(cfg.get("base_lora_path") or ""))
if not base.is_dir() or not any(base.glob("*.safetensors")):
    for cand in ("./checkpoints/qwen_image21_lora_a6000_max", "./checkpoints/qwen_image21_lora"):
        cp = Path(cand)
        if cp.is_dir() and any(cp.glob("*.safetensors")):
            cfg["base_lora_path"] = str(cp)
            break

for key, val in cfg.items():
    if val is None:
        continue
    flag = f"--{key.replace('_', '-')}"
    if isinstance(val, bool):
        print(flag if val else f"--no-{key.replace('_', '-')}")
    else:
        print(f"{flag}={val}")
PYEOF
)

exec "$PYTHON_BIN" -m krivex_training.polish.train_post_sft "${NFT_FLAGS[@]}" "$@"
