#!/usr/bin/env bash
# 单关一条命令：route -> 采集 -> 训练 -> 闭环验收。
#
#   scripts/build_reference_model.sh 1-3
#
# 依赖两个 venv：采集/闭环用 .venv314（nes-py），训练用 .venv（scikit-learn）。
# 不需要先改 configs：采集/验收都直接用 route 自带的 prefix 与起点。
#
# 退出码：0=清关且零掉命；非 0=某一步失败（会保留已有产物，便于排查）。
set -euo pipefail

LEVEL="${1:?用法: scripts/build_reference_model.sh <关卡，如 1-3>}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export FCA_GAMES="${FCA_GAMES:-configs/games_reference.toml}"
export PYTHONPATH="$ROOT/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

ROUTE="data/routes/reference_${LEVEL}.json"
DATA="data/local_policy/reference_${LEVEL}_normal.npz"
MODEL="models/reference_${LEVEL}_normal.npz"
ROM_MD5="8e3630186e35d477231bf8fd50e54cdd"

[[ -f "$ROUTE" ]] || { echo "缺少 route：$ROUTE（先跑 scripts/tas_chain.py）" >&2; exit 2; }

echo "== collect ${LEVEL}"
.venv314/bin/python scripts/collect_local_policy.py \
  --game supermario_reference --route "$ROUTE" --use-route-prefix --out "$DATA"

echo "== train ${LEVEL}"
.venv/bin/python scripts/train_local_policy.py \
  --data "$DATA" --out "$MODEL" \
  --hidden 512 256 --max-iter 2000 --n-iter-no-change 120 --seed 1 \
  --rom-md5 "$ROM_MD5" \
  --backend "nes-py (tas_chain route)" \
  --frame-semantics "state frame f, action applied on f to reach f+1"

echo "== eval ${LEVEL} (closed loop)"
.venv314/bin/python scripts/eval_level_model.py \
  --model "$MODEL" --route "$ROUTE" --max-frames 6000
