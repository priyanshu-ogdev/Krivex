#!/usr/bin/env bash
set -euo pipefail

CONFIG="${1:-training/configs/polish_qwen_image21_lora_a6000_max.yaml}"
if [ "$#" -gt 0 ]; then
    shift
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

# Detect and activate virtualenv (prefer GPU WSL venv /opt/krivex-venv)
for venv_candidate in "/opt/krivex-venv" "$ROOT/.venv" "$ROOT/.venv-forge"; do
    if [ -f "$venv_candidate/bin/activate" ]; then
        # shellcheck disable=SC1090
        source "$venv_candidate/bin/activate"
        break
    fi
done

PYTHON_CMD="python3"
if ! command -v python3 &>/dev/null; then
    PYTHON_CMD="python"
fi

export PYTHONPATH="$ROOT/training/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-max_split_size_mb:512}"
export TOKENIZERS_PARALLELISM=false

echo -e "\033[1;36mRunning Qwen-Image-2.1 SFT DoRA preflight and launcher ($CONFIG)...\033[0m"
"${PYTHON_CMD}" -m krivex_training.polish.train_preflight "$CONFIG" "$@"

echo -e "\033[1;36mVerifying/writing dataset provenance & serving model manifest...\033[0m"
"${PYTHON_CMD}" - "$CONFIG" <<'PYEOF'
import json
import subprocess
import sys
from pathlib import Path

import yaml

from krivex_training.polish.qwen_manifest import validate_manifest

config = yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8"))
manifest_file = Path(config["output_dir"]) / "manifest.json"
if config.get("trainer_backend") == "krivex_sft_dora" and manifest_file.is_file():
    existing_manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    validate_manifest(existing_manifest, strict=True)
    print(f"Verified trainer manifest (use_rslora={existing_manifest.get('use_rslora')}): {manifest_file}")
else:
    receipt = json.loads((Path(config["dataset_name"]) / "dataset_receipt.json").read_text(encoding="utf-8"))
    args = [
        sys.executable, "scripts/training/write_qwen_image21_manifest.py",
        config["output_dir"], "--dataset-dir", config["dataset_name"],
        "--base-revision", config["pretrained_model_revision"],
        "--resolution", str(config.get("resolution", 1024)),
        "--inference-steps", str(config.get("validation_num_inference_steps", 40)),
        "--rank", str(config["rank"]), "--lora-alpha", str(config["lora_alpha"]),
        "--lora-target-modules", config.get("lora_layers", ""),
        "--adaptation", "dora" if config.get("use_dora", True) else "lora",
        "--dataset-manifest-sha256", receipt["manifest_sha256"],
        "--split-counts-json", json.dumps(receipt["split_counts"], sort_keys=True),
    ]
    if "use_rslora" in config and config["use_rslora"] is not None:
        args.append("--use-rslora" if bool(config["use_rslora"]) else "--no-use-rslora")
    subprocess.run(args, check=True)
PYEOF

echo -e "\033[1;32mDone. SFT DoRA adapter ready at the output_dir in $CONFIG.\033[0m"
