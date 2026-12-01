#!/usr/bin/env bash
# Laya stage 2 at a 2,048-token option budget (max_len 4,096), micro-batch 4 x 16 accumulation (effective 64, as Laya's
# default 8 x 8; 8 x 8 ran out of GPU memory at step ~600), then label suite, typed decisions, context suite, summary.
cd "$(dirname "$0")/.." || exit 1
L=logs/fair
export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
step() { local n=$1 lim=$2; shift 2; echo "$(date '+%F %T') start $n" >> "$L/summary.log"; timeout "$lim" "$@" > "$L/$n.log" 2>&1
         local rc=$?; echo "$(date '+%F %T') end   $n (exit $rc$([ $rc -eq 124 ] && echo ', TIME LIMIT')) $(tr '\r' '\n' < "$L/$n.log" | grep -E '^\{|done:|saved' | tail -1 | cut -c1-300)" >> "$L/summary.log"; }
ITEMS="data/stage2/eval_heldout_sources.jsonl data/stage2/eval_banking77_names.jsonl data/stage2/eval_banking77_desc.jsonl data/stage2/eval_clinc150.jsonl"
step s2-laya-big-train 6h uv run python -m cls.eval.laya_finetune --data data/stage2/train_laya.jsonl --out checkpoints/s2-laya-big \
    --epochs 1 --max-len 4096 --head-max-len 2048 --micro-batch 4 --grad-accum 16 --no-track
step s2-laya-big-labels 60m uv run python scripts/eval_context_suite.py laya --ckpt checkpoints/s2-laya-big --name s2-laya-big --items $ITEMS
step s2-laya-big-td 30m uv run python scripts/eval_typed_decisions.py laya --ckpt checkpoints/s2-laya-big --name s2-laya-big
step s2-laya-big-context 60m uv run python scripts/eval_context_suite.py laya --ckpt checkpoints/s2-laya-big --name s2-laya-big
uv run python scripts/summarize_lidmx.py --x s2x-lidm --laya s2-laya-big --lidm s2-laya >> "$L/summary.log" 2>&1
echo "$(date '+%F %T') Laya large-budget run finished" >> "$L/summary.log"
