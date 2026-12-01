#!/usr/bin/env bash
# Step 3: one more stage-2 pass on minimal pairs (VitaminC claim pairs whose evidence revisions flip the label) + equal
# stage-2 replay, for both models from their stage-2 checkpoints, then VitaminC (now in-domain), PAWS (transfer,
# evaluation only), the context suite and typed decisions. Hard time limit per step; logs/minpairs/.
cd "$(dirname "$0")/.." || exit 1
L=logs/minpairs
mkdir -p "$L"
export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
step() { local n=$1 lim=$2; shift 2; echo "$(date '+%F %T') start $n" >> "$L/summary.log"; timeout "$lim" "$@" > "$L/$n.log" 2>&1
         local rc=$?; echo "$(date '+%F %T') end   $n (exit $rc$([ $rc -eq 124 ] && echo ', TIME LIMIT')) $(tr '\r' '\n' < "$L/$n.log" | grep -E '^\{|done:|saved' | tail -1 | cut -c1-300)" >> "$L/summary.log"; }
CS="uv run python scripts/eval_context_suite.py"
EV="uv run python scripts/eval_typed_decisions.py"
P="data/minpairs/eval_vitaminc_pairs.jsonl data/minpairs/eval_paws.jsonl"
step s2xv-train 3h uv run python -m cls.train --run B --experiment stage2 --encoder answerdotai/ModernBERT-large --encoder-lora 16 \
    --option-attn state --init checkpoints/s2x-lidm/last.pt --data data/minpairs/train.jsonl --val data/minpairs/dev.jsonl \
    --epochs 1 --batch 32 --micro-batch 8 --lr 5e-5 --max-len 1024 --max-opt-len 128 --val-every 500 --name s2xv-lidm
step s2v-laya-train 2h uv run python -m cls.eval.laya_finetune --base "$PWD/checkpoints/s2-laya" --data data/minpairs/train_laya.jsonl \
    --out checkpoints/s2v-laya --epochs 1 --max-len 1024 --head-max-len 512 --no-track
for m in "lidm checkpoints/s2xv-lidm/last.pt s2xv-lidm" "lidm checkpoints/s2x-lidm/last.pt s2x-lidm" \
         "laya checkpoints/s2v-laya s2v-laya" "laya checkpoints/s2-laya s2-laya"; do
    set -- $m
    step "$3-pairs" 45m $CS $1 --ckpt $2 --name "$3-minpairs" --items $P
done
step s2xv-context 60m $CS lidm --ckpt checkpoints/s2xv-lidm/last.pt --name s2xv-lidm
step s2v-laya-context 60m $CS laya --ckpt checkpoints/s2v-laya --name s2v-laya
step s2xv-td 30m $EV lidm --ckpt checkpoints/s2xv-lidm/last.pt --name s2xv-lidm
step s2v-laya-td 30m $EV laya --ckpt checkpoints/s2v-laya --name s2v-laya
echo "$(date '+%F %T') minimal-pair chain finished" >> "$L/summary.log"
