#!/usr/bin/env bash
# Fair-comparison checks for the finished LIDM-X recipe (logs/fair/):
#   A  3a then soft 2c, stacked (s3acs-lidm)
#   B  Laya with soft 2c (s2cs-laya), the same soft gold LIDM-X got
#   C  seeds 1 and 2 of soft 2c for both models
#   D  Laya stage 2 at a 2,048-token option budget (s2-laya-big), then the label suite, typed decisions and context suite
# Hard time limit per step; summary in logs/fair/summary.log.
cd "$(dirname "$0")/.." || exit 1
L=logs/fair
mkdir -p "$L"
export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
step() { local n=$1 lim=$2; shift 2; echo "$(date '+%F %T') start $n" >> "$L/summary.log"; timeout "$lim" "$@" > "$L/$n.log" 2>&1
         local rc=$?; echo "$(date '+%F %T') end   $n (exit $rc$([ $rc -eq 124 ] && echo ', TIME LIMIT')) $(tr '\r' '\n' < "$L/$n.log" | grep -E '^\{|done:|saved' | tail -1 | cut -c1-300)" >> "$L/summary.log"; }
EV="uv run python scripts/eval_typed_decisions.py"
lidm2c() {  # lidm2c <name> <init> <seed>
    step "$1-train" 90m uv run python -m cls.train --run B --experiment typed_decisions --encoder answerdotai/ModernBERT-large \
        --encoder-lora 16 --init "$2" --data data/td/train.jsonl --val data/td/dev.jsonl --epochs 6 --batch 32 --micro-batch 16 \
        --lr 1e-4 --max-len 1024 --select acc --option-attn state --soft-targets --seed "$3" --name "$1"
    step "$1-td" 20m $EV lidm --ckpt "checkpoints/$1/best.pt" --name "$1"
    step "$1-dev" 20m $EV lidm --ckpt "checkpoints/$1/best.pt" --test data/td/dev.jsonl --name "$1-dev" --no-track
}
laya2c() {  # laya2c <name> <seed>
    step "$1-train" 60m uv run python -m cls.eval.laya_finetune --base "$PWD/checkpoints/s2-laya" --data data/td/train_laya_soft.jsonl \
        --out "checkpoints/$1" --epochs 4 --max-len 1024 --encoder-lr 2.5e-5 --head-lr 1e-4 --seed "$2" --no-track
    step "$1-td" 20m $EV laya --ckpt "checkpoints/$1" --name "$1"
    step "$1-dev" 20m $EV laya --ckpt "checkpoints/$1" --test data/td/dev.jsonl --name "$1-dev" --no-track
}
# A, B
lidm2c s3acs-lidm checkpoints/s3a-lidm/last.pt 0
laya2c s2cs-laya 0
step cmp-x-vs-laya 5m uv run python scripts/compare_typed_decisions.py s2xcs-lidm s2cs-laya
step cmp-stack 5m uv run python scripts/compare_typed_decisions.py s3acs-lidm s2xcs-lidm
# C
for s in 1 2; do lidm2c "s2xcs-s$s-lidm" checkpoints/s2x-lidm/last.pt $s; laya2c "s2cs-laya-s$s" $s; done
uv run python scripts/summarize_seeds.py >> "$L/summary.log" 2>&1
# D
step s2-laya-big-train 5h uv run python -m cls.eval.laya_finetune --data data/stage2/train_laya.jsonl --out checkpoints/s2-laya-big \
    --epochs 1 --max-len 4096 --head-max-len 2048 --no-track
ITEMS="data/stage2/eval_heldout_sources.jsonl data/stage2/eval_banking77_names.jsonl data/stage2/eval_banking77_desc.jsonl data/stage2/eval_clinc150.jsonl"
step s2-laya-big-labels 60m uv run python scripts/eval_context_suite.py laya --ckpt checkpoints/s2-laya-big --name s2-laya-big --items $ITEMS
step s2-laya-big-td 30m $EV laya --ckpt checkpoints/s2-laya-big --name s2-laya-big
step s2-laya-big-context 60m uv run python scripts/eval_context_suite.py laya --ckpt checkpoints/s2-laya-big --name s2-laya-big
uv run python scripts/summarize_lidmx.py --x s2x-lidm --laya s2-laya-big --lidm s2-laya >> "$L/summary.log" 2>&1
echo "$(date '+%F %T') fair checks finished" >> "$L/summary.log"
