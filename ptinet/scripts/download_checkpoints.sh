#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p checkpoints
assets=$(.venv/bin/python -c 'import json; print("\n".join(row["release_tag"] + " " + row["asset_name"] for row in json.load(open("results/checkpoint_assets.json"))))')
while read -r tag name; do
  wget -c --tries=3 --timeout=60 -O "checkpoints/$name" "https://github.com/BalaneML/AdvancedAI/releases/download/$tag/$name"
done <<< "$assets"
.venv/bin/python tools/verify_checkpoints.py
