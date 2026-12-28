#!/usr/bin/env bash
# Default demo: the authors' harness (Table I and Table II protocols), then the same solves with the
# joint vectors stored and checked by docker/verify.py (own FK, limits and sphere/obstacle test).
# Results go to $OUT_DIR (default: a new temporary directory).
set -euo pipefail
cd "$(dirname "$0")/.."
OUT_DIR="${OUT_DIR:-$(mktemp -d)}"
N="${NUM_TARGETS:-100}"
echo "[demo] authors' harness, open world"
python3 benchmark/hjcd_ik_bench.py --skip-grid-codegen --num-targets "$N" \
  --yaml-out "$OUT_DIR/open.yml" --csv-out "$OUT_DIR/open.csv"
echo "[demo] authors' harness, collision-free box_panda"
python3 benchmark/hjcd_ik_bench.py --skip-grid-codegen --collision-free --target-mode cylinder \
  --problems-json tests/mb_problems.json --problem-set box_panda --max-targets "$N" \
  --yaml-out "$OUT_DIR/box.yml" --csv-out "$OUT_DIR/box.csv"
echo "[demo] same protocol, joint vectors stored for the independent check"
python3 docker/collect.py --api current --num-targets "$N" --out "$OUT_DIR/hjcd.jsonl" --targets-out "$OUT_DIR/targets.json"
python3 docker/verify.py --gate "$OUT_DIR/hjcd.jsonl"
