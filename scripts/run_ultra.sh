#!/usr/bin/env bash
# Step 4: production retrain on UltraBERT-380M, LIDM-X and the same-backbone joint baseline (Laya's architecture and
# trainer on bare UltraBERT, checkpoints/laya-ultra-base from scripts/make_laya_base.py), same data at every stage:
#   stage 1 full, unlooped (data/stage1p, scripts/prepare_stage1p.py; LIDM-X ~13.7 h at 12.9 s per step) -> stage 2 hard -> evaluation
#   -> 3a for the general LIDM-X model (+ votes, temperatures, abstain by confidence)
#   -> soft 2c on typed decisions, 3 seeds per model -> typed decisions, minimal pairs, seed summary.
# Waits for the minimal-pair chain (one GPU); smoke-tests both trainers first and stops if either fails.
# Hard time limit per step; logs/ultra/summary.log.
cd "$(dirname "$0")/.." || exit 1
L=logs/ultra
mkdir -p "$L"
export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
step() { local n=$1 lim=$2; shift 2; echo "$(date '+%F %T') start $n" >> "$L/summary.log"; timeout "$lim" "$@" > "$L/$n.log" 2>&1
         local rc=$?; echo "$(date '+%F %T') end   $n (exit $rc$([ $rc -eq 124 ] && echo ', TIME LIMIT')) $(tr '\r' '\n' < "$L/$n.log" | grep -E '^\{|done:|saved' | tail -1 | cut -c1-300)" >> "$L/summary.log"; return $rc; }
until grep -q "minimal-pair chain finished" logs/minpairs/summary.log 2>/dev/null; do sleep 60; done

ENC=dmis-lab/UltraBERT-380M
X="uv run python -m cls.train --run B --encoder $ENC --encoder-lora 16 --option-attn state"
LF="uv run python -m cls.eval.laya_finetune"
EV="uv run python scripts/eval_typed_decisions.py"
CS="uv run python scripts/eval_context_suite.py"
ITEMS="data/stage2/eval_heldout_sources.jsonl data/stage2/eval_banking77_names.jsonl data/stage2/eval_banking77_desc.jsonl data/stage2/eval_clinc150.jsonl"
P="data/minpairs/eval_vitaminc_pairs.jsonl data/minpairs/eval_paws.jsonl"
S1="--stage1 --data data/stage1p/train.jsonl --val data/stage1b_val.jsonl"

# RESUME=1 scripts/run_ultra.sh: after a pause, continue LIDM-X stage 1 from its last.pt (no smoke tests)
if [ -z "$RESUME" ]; then
# 0. smoke: 3 stage-1 steps of LIDM-X, 200 rows through Laya's trainer
head -200 data/stage1p/train_laya.jsonl > "$L/smoke_laya.jsonl"
step u-smoke-lidm 30m $X $S1 --limit 384 --val-every 100000 --name u-smoke-lidm \
  && step u-smoke-laya 20m $LF --base "$PWD/checkpoints/laya-ultra-base" --data "$L/smoke_laya.jsonl" --out "$L/smoke-laya" \
       --epochs 1 --max-len 1024 --head-max-len 512 --no-track \
  || { echo "$(date '+%F %T') smoke failed: chain stopped" >> "$L/summary.log"; exit 1; }
rm -rf checkpoints/u-smoke-lidm "$L/smoke-laya"

# 1. stage 1 full (489,713 questions, one pass)
step u-s1-lidm 16h $X $S1 --name u-s1-lidm
else
step "u-s1-lidm-resume$RESUME" 16h $X $S1 --name u-s1-lidm --resume checkpoints/u-s1-lidm/last.pt \
  || { echo "$(date '+%F %T') resume failed: chain stopped" >> "$L/summary.log"; exit 1; }
fi
step u-s1-laya 10h $LF --base "$PWD/checkpoints/laya-ultra-base" --data data/stage1p/train_laya.jsonl --out checkpoints/u-s1-laya \
    --epochs 1 --max-len 1024 --head-max-len 512 --no-track
# 2. stage 2 hard, as s2x-lidm / s2-laya
step u-s2-lidm 6h $X --experiment stage2 --init checkpoints/u-s1-lidm/last.pt --data data/stage2/train.jsonl \
    --val data/stage2/dev.jsonl --epochs 1 --batch 32 --micro-batch 8 --lr 1e-4 --max-len 1024 --max-opt-len 128 \
    --val-every 1000 --max-tokens 50000 --name u-s2-lidm
step u-s2-laya 6h $LF --base "$PWD/checkpoints/u-s1-laya" --data data/stage2/train_laya.jsonl --out checkpoints/u-s2-laya \
    --epochs 1 --max-len 1024 --head-max-len 512 --no-track
for m in "lidm checkpoints/u-s2-lidm/last.pt u-s2-lidm" "laya checkpoints/u-s2-laya u-s2-laya"; do
    set -- $m
    step "$3-td" 30m $EV $1 --ckpt $2 --name $3
    step "$3-context" 90m $CS $1 --ckpt $2 --name $3
    step "$3-labels" 90m $CS $1 --ckpt $2 --name $3 --items $ITEMS
    step "$3-pairs" 45m $CS $1 --ckpt $2 --name "$3-minpairs" --items $P
done
# 3a: the general LIDM-X model (soft human votes, low lr, replay), then per-deployment temperatures and abstain by confidence
step u-s3a-lidm 3h $X --experiment stage3 --init checkpoints/u-s2-lidm/last.pt --data data/stage3/train.jsonl \
    --val data/stage3/dev.jsonl --epochs 1 --batch 32 --micro-batch 8 --lr 1e-5 --max-len 1024 --max-opt-len 128 \
    --val-every 1000 --soft-targets --name u-s3a-lidm
step u-s3a-votes 60m uv run python scripts/eval_soft_labels.py lidm --ckpt checkpoints/u-s3a-lidm/last.pt --name u-s3a-lidm
step u-s2-votes 60m uv run python scripts/eval_soft_labels.py lidm --ckpt checkpoints/u-s2-lidm/last.pt --name u-s2-lidm
step u-s3a-temps 60m uv run python scripts/fit_temperatures.py checkpoints/u-s3a-lidm/last.pt
step u-abstain 60m uv run python scripts/eval_abstain_confidence.py --lidm checkpoints/u-s2-lidm/last.pt checkpoints/u-s3a-lidm/last.pt \
    --laya checkpoints/u-s2-laya
# soft 2c per task, 3 seeds per model, from stage 2
lidm2c() {  # lidm2c <name> <seed>
    step "$1-train" 2h $X --experiment typed_decisions --init checkpoints/u-s2-lidm/last.pt --data data/td/train.jsonl \
        --val data/td/dev.jsonl --epochs 6 --batch 32 --micro-batch 16 --lr 1e-4 --max-len 1024 --select acc --soft-targets \
        --seed "$2" --name "$1"
    step "$1-td" 20m $EV lidm --ckpt "checkpoints/$1/best.pt" --name "$1"
    step "$1-dev" 20m $EV lidm --ckpt "checkpoints/$1/best.pt" --test data/td/dev.jsonl --name "$1-dev" --no-track
}
laya2c() {  # laya2c <name> <seed>
    step "$1-train" 90m $LF --base "$PWD/checkpoints/u-s2-laya" --data data/td/train_laya_soft.jsonl --out "checkpoints/$1" \
        --epochs 4 --max-len 1024 --encoder-lr 2.5e-5 --head-lr 1e-4 --seed "$2" --no-track
    step "$1-td" 20m $EV laya --ckpt "checkpoints/$1" --name "$1"
    step "$1-dev" 20m $EV laya --ckpt "checkpoints/$1" --test data/td/dev.jsonl --name "$1-dev" --no-track
}
for s in 0 1 2; do lidm2c "u-cs-s$s-lidm" $s; laya2c "u-cs-s$s-laya" $s; done
step u-cs-lidm-pairs 45m $CS lidm --ckpt checkpoints/u-cs-s0-lidm/best.pt --name u-cs-s0-lidm-minpairs --items $P
step u-cs-laya-pairs 45m $CS laya --ckpt checkpoints/u-cs-s0-laya --name u-cs-s0-laya-minpairs --items $P
uv run python scripts/summarize_seeds.py >> "$L/summary.log" 2>&1
echo "$(date '+%F %T') UltraBERT chain finished" >> "$L/summary.log"
