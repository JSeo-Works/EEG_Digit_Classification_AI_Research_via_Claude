#!/usr/bin/env bash
# Build the working environment from a fresh clone:
#   1. Python virtual environment and pinned packages
#   2. the four raw MindBigData Open DB archives, downloaded from the source
#      site into data/raw/ and verified against their SHA-256 sums
#   3. per-trial arrays in data/processed/
# Safe to re-run: steps that are already done are skipped.
set -euo pipefail
cd "$(dirname "$0")/.."

if [ ! -x .venv/bin/python ]; then
  python3 -m venv .venv
fi
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q -r requirements.txt
# CPU build of PyTorch (the version the deep-learning results were produced with)
.venv/bin/pip install -q torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu

mkdir -p data/raw
base=https://www.mindbigdata.com/opendb
while read -r sum file; do
  if [ ! -s "data/raw/$file" ]; then
    echo "downloading $file"
    curl -fsSL --retry 4 -o "data/raw/$file.part" "$base/$file"
    mv "data/raw/$file.part" "data/raw/$file"
  fi
  echo "$sum  data/raw/$file" | sha256sum --check --quiet
done <<'SUMS'
c7945dc9720b89da0c664082738b8c5237f1c37b3471ee1adb791aab4e41aeb8 MindBigData-EP-v1.0.zip
63a86daa6b8556a86811bd8bb328ab8d94b10f0df76fd5cb45b8878b8246d2d2 MindBigData-IN-v1.06.zip
13a384df387fd4de6b26c51d84dee65e917df4e6877d8e71df89084b49e1be0b MindBigData-MU-v1.0.zip
f8ebd78969c5b75cbdcc171ecf70bbc05bca67511c50893a3fe4b5b0e4724daa MindBigData-MW-v1.0.zip
SUMS

for device in IN MU MW EP; do
  if [ ! -s "data/processed/$device.npz" ]; then
    echo "preparing $device"
    .venv/bin/python src/prepare_data.py --device "$device" > /dev/null
  fi
done

# Confirm the processed data has the expected number of events per device.
.venv/bin/python - <<'PY'
import json
from pathlib import Path

expected = {"EP": 65004, "IN": 11650, "MU": 40348, "MW": 67617}
for device, n in expected.items():
    kept = json.loads(Path(f"data/processed/{device}_stats.json").read_text())["events_kept"]
    assert kept == n, f"{device}: expected {n} events, got {kept}"
    print(f"{device}: {kept} events")
print("bootstrap complete")
PY
