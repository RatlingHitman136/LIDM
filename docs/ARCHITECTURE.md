# Architecture

The initial design, with its evidence and citations, is [DESIGN.md](DESIGN.md) (snapshot of the 2026-11-09
design doc); the data research behind it is [DATASETS.md](DATASETS.md). This file is the short version of
what is **built** and where it departs from that design. Results: [RESULTS.md](RESULTS.md).

## Baseline: Laya (joint, single sequence)
`[state][question][opt1 [MASK]]...[optN [MASK]]` → bidirectional encoder → 2-layer decision head (~26M) →
option-marker scorer at each `[MASK]` → softmax over options. All options share one head budget (192 tokens shipped,
512 in our runs). Every token sees every other token. Above ~20 options the options crowd each other (RESULTS.md,
M0 finding 1; at a 2,048-token budget Laya gets worse on long options, "Fair-comparison checks").

## LIDM-X: two passes, options read the state at every layer (adopted 2026-11-20)

```
 [CLS] state [SEP] question [SEP] ──► pass A: encoder layers (self-attention only) ──────────────┐ K/V of every layer
                                                                                                 ▼
 [CLS] [MASK] option_k [SEP]      ──► pass B: same layers, one row per (question, option): ──► per-layer outputs
   (k = 1..N, positions from len(A))   attention keys = [pass-A K/V of that layer ; own tokens]
                                                         │
             LN each layer, softmax layer mix per pass ──┴─► fusion head (2 blocks) ─► marker logits ─► softmax per question
```

1. **Pass A** (`Encoder.encode_x`): `[CLS] state [SEP] question [SEP]`, state truncated at `--max-len` (512 in
   stage 1, 1024 later). It attends only to itself, so its states do not depend on the options. The question stays
   with the state, which `noul` needs.
2. **Pass B, LIDM-X** (`--option-attn state`, `model._x_forward`): `[CLS] [MASK] option [SEP]`, truncated at
   `--max-opt-len` (64 in stage 1, 128 later). There is one encoder row per (question, option). At every layer each
   option token attends to its own question's pass-A keys and values plus its own tokens, never to other options.
   - **Positions:** every option starts at position len(A). Scores therefore do not depend on option order.
   - **Local layers:** they keep the encoder's own bidirectional window, |Δposition| ≤ `sliding_window`, on these
     positions.
   - **Equivalence:** this equals one packed `[A; option]` pass with that mask. `tests/test_lidmx.py` checks it
     layer by layer against Hugging Face's forward for ModernBERT and UltraBERT.
   - **No new parameters.**
3. **Encoder adapter** (`model._Arch`): the custom loops call the encoder's own modules through a small adapter, so
   **ModernBERT** (fused `Wqkv`, GeGLU, LayerNorm) and **UltraBERT** (separate q/k/v projections, SwiGLU, RMSNorm,
   window 128) share one code path. Grouped key/value heads are not supported.
4. **LoRA** (`--encoder-lora 16`): r=16, alpha 32, dropout 0.05, shared by both passes, with gradient
   checkpointing. Targets are Wqkv / Wo / Wi on ModernBERT and q/k/v/o and gate/up/down projections on UltraBERT.
   Only the LoRA weights are saved (`encoder_lora`). `load_model(path, merge_lora=True)` folds them into the base
   weights for inference: −27% latency on ModernBERT, with ~1% of answers flipping from bf16 rounding.
5. **Layer mix**: each pass learns a softmax mix over all layers, and each layer is LayerNormed (no affine) before
   mixing (see "Deviations").
6. **Fusion head** (`cls.head.FusionHead`, 2 blocks):
   - self-attention over all option tokens of a question, packed with no padding inside the question;
   - cross-attention to pass A;
   - a gated FFN, GeGLU or SwiGLU to match the encoder (`act`);
   - sandwich norm.
   It uses no positions across options. It is initialised from the encoder's top layers; UltraBERT's separate
   projections are concatenated. Looping (run C: per-loop FFN LoRA, sampled loop count, checkpointed blocks) is
   built but gave nothing in stage 1 or stage 2.
7. **`dual_score` prior**: logit += learned scale × cosine of pass A and the option. `--prior bge|self` uses an
   external or the encoder's own retrieval embedding.
8. **Typed outputs**: `choice` is a softmax over options; `noul` is the option pair ("no", "yes"); `score` is a
   softmax over ordered levels.
9. **Loss** (`decision_loss`):
   - cross-entropy plus 0.5 × RPS for `score`;
   - with `--soft-targets`, cross-entropy against the item's target distribution (`soft`) plus RPS on its
     cumulative distribution.
10. **Calibration** (`cls/calibration.py`): one temperature per question type × option-count bucket (2, 3-4, 5-8,
    9-16, 17+). They are fitted on held-out questions (`scripts/fit_temperatures.py`) and saved as
    `temperatures.json` next to the checkpoint; evaluations take `--temps`.
11. **Abstaining**: for abstain wordings the model never trained on, answer from the real options and abstain below a
    confidence threshold (`scripts/eval_abstain_confidence.py`). Keep an abstain option whose wording was trained
    (RESULTS.md, "UltraBERT-380M retrain").

**LIDM** (`--option-attn none`, the original late split) encodes each distinct option string alone and meets the
state only in the head. It is cacheable per option, but loses 8 points where options must be read against the
state. **LIDM-DJ** (`--option-attn dj --joint-layers 7`, `model._dj_forward`) runs the top 7 layers jointly per
option. It was rejected: −10.3 on the primary metric. Both remain in the code for comparisons.

## Training options (`cls.train`)
- `--encoder <hf name>`: ModernBERT- or UltraBERT-architecture checkpoints. The head takes its sizes from the config.
- `--stage1`: stage-1 defaults (one pass, batch 128, micro-batch 16, validation every 500, `best.pt` by `val_acc_zs`).
- `--init <ckpt>`: head and LoRA from an earlier stage, with fresh AdamW and warm-up.
- `--resume <last.pt>` continues the same run. It restores the weights, the LR schedule, the position in the seeded
  data order and the best score. AdamW moments restart, because checkpoints do not hold them. The run must match
  in data, seed and batch size.
- `--max-tokens`: splits micro-batches by padded encoder tokens. It counts LIDM-X's per-option state copies, so it
  changes memory only, not the gradient.
- `--soft-targets`, `--select acc|loss|zs`, `--option-vector marker|pooled`, `--prior`, `--seed`.
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` is set by the trainer, which avoids fragmentation.

## Deviations from DESIGN.md, and why
| Change | Why (evidence) |
|---|---|
| Options read pass A at every encoder layer (LIDM-X), not only in the head | The late split lost 8.1 points against Laya on the rows that need options read against the state; LIDM-X turned that into +2.7 (RESULTS.md, "LIDM-X"). |
| Production encoder UltraBERT-380M, not ModernBERT-large | Same-size, Apache-2.0, 32k context; with the cleaner stage 1 it lifts LIDM-X on almost every task (typed decisions 0.551 → 0.598, RACE +10). |
| LayerNorm each encoder layer before the softmax mix | ModernBERT's raw residual stream grows from token norm ~30 (layer 1) to ~1,200 (layers 20-27), with single dimensions up to ~27,000; mixed raw, it gave input-independent logits (RESULTS.md, M1). |
| Layer-mix weights and dual scale at LR 1e-2 (`--scalar-lr`) | At 1e-4 the 28 mix weights stayed exactly uniform; at 1e-2 the mix moves to layers 22-26. |
| Encoder LoRA r=16 from stage 1 | Frozen, every head memorised labels (Banking77 0.044); with LoRA it reads unseen labels (RESULTS.md, stage 1). |
| Soft targets in the task fine-tune (2c), hard labels in stage 2 | Soft 2c: typed decisions 0.774 → 0.793, Brier vs soft gold 0.261 → 0.049; a soft stage-2 pass adds nothing. |
| 3a only for the general model | 3a before a task fine-tune costs 1.75 points (RESULTS.md, "Fair-comparison checks"). |
| Abstain by confidence for unfamiliar abstain wordings | The abstain-option prior flips with its wording (CondaQA 0.58 vs 0.23); confidence-based abstaining gains +4 to +7 there. |
| Options encoded per micro-batch, not cached for the run | Caching all layers costs ~57 KB per token, and LIDM-X option states depend on the question anyway. |
| Head input packed per question; steps length-sorted before micro-batching | Batches were ~89% padding in the head; same gradient, 1.42 → 0.62 s/step and 5.8 → 3.5 GB (stage 1, LIDM). |

## Known limits
- **Latency.** Pass A is re-encoded for every question of a case, and pass B runs one row per option × question.
  LIDM-X takes 71 ms per 5-question case on UltraBERT, against 46 ms for the joint model. Encoding the state once
  per case needs a retrained model with a shared state (BACKLOG.md).
- **Short intent names.** A plain bi-encoder still wins on Banking77 names (bge 0.696 vs 0.642). A retrieval prior
  blended in at inference does not fix it without hurting other label sets.
- **Fine word-level contrasts.** PAWS 0.657, against 0.691 for the joint model from the same encoder.

## Code layout
```
src/cls/model.py        Encoder (passes A/B, encode_x for LIDM-X / LIDM-DJ, _Arch adapter, LoRA, merge), LIDM, decision_loss
src/cls/head.py         FusionBlock / FusionHead (GeGLU or SwiGLU, looping, per-loop LoRA, block checkpointing)
src/cls/train.py        training (stage 1 / 2 / 3a / 2c; --init, --resume, --soft-targets, --max-tokens), load_model
src/cls/calibration.py  temperatures per question type x option-count bucket
src/cls/data/           stage1 (label reading), stage2 (decision mix), stage3 (human votes), context_suite, typed (schema, Laya rows)
src/cls/eval/           harness, Laya baseline and fine-tune wrapper
scripts/                prepare_*, run_* chains, eval_*, summarize_*, fit_temperatures, profile_latency, make_laya_base
tests/                  LIDM-X / LIDM-DJ vs HF forward, order invariance, head packing, looping, losses, calibration, data
```
Not built: early exit, unpadded / flash encoder passes for LIDM-X, a state shared across a case's questions.
