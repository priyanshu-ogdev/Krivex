#!/usr/bin/env bash
set -euo pipefail

DATA_FORGE_DATA_ROOT="${1:?Usage: sync_from_data_forge_dpo.sh <data_forge_data_root> [data/krivex_preference_pairs.db]}"
PREF_DB="${2:-data/krivex_preference_pairs.db}"

echo -e "\033[1;36mSyncing preference pairs from data-forge ($DATA_FORGE_DATA_ROOT) -> $PREF_DB...\033[0m"
for venv_candidate in "/opt/krivex-venv" ".venv" ".venv-forge"; do
    if [ -f "$venv_candidate/bin/activate" ]; then
        # shellcheck disable=SC1090
        source "$venv_candidate/bin/activate"
        break
    fi
done

python3 - "$DATA_FORGE_DATA_ROOT" "$PREF_DB" <<'PYEOF'
import sys
from krivex_training.dpo.preference_store import PreferenceStore
from krivex_inference.backends.blob_store_singleton import get_blob_store
from krivex_training.data_forge_bridge.sync_dpo_pairs import sync

data_root, pref_db = sys.argv[1:3]
store = PreferenceStore(db_path=pref_db)
try:
    counts = sync(data_root, store, get_blob_store())
    print("Imported:", counts)
finally:
    store.close()
PYEOF

echo -e "\033[1;32mDone.\033[0m"
