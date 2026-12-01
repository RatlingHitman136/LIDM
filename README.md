# LIDM — two-pass typed-decision model (LIDM-X)

A small encoder-based zero-shot decision model in the style of TypeSafe's **Jev** and Convai's **Laya**:
given a state (text/JSON), a question, and N candidate options with natural-language descriptions, return
calibrated probabilities over the options in a single non-autoregressive forward pass. No text generation.

Laya packs the state, question and all options into one sequence. LIDM reads them in two passes instead:
- **Pass A** reads the state and the question.
- **Pass B** reads each option, one encoder row per option.
- **The adopted variant, LIDM-X:** every option token attends to its question's pass-A keys and values at every
  encoder layer. Options never compete for one sequence budget, and their scores do not depend on option order.

**Write-up of the project and its results:**
[reports/LIDM-X write-up.md](reports/LIDM-X%20write-up.md).

## Status (2026-11-26)

The production model is LIDM-X on **UltraBERT-380M** (Apache-2.0). It is trained only on commercially licensed
data, through stage 1 → stage 2 → 3a (general model) or soft 2c (per task).

**Against a joint encoder** (Laya's architecture trained from the same bare encoder on the same data):
- **After stage 2, LIDM-X leads on 12 of 18 evaluations:**
  - typed decisions on unseen schemas 0.598 vs 0.550;
  - RACE +12, SQuAD 2.0 +8, BoolQ +7;
  - questions with 13-40 options +22.
- **Ties** on VitaminC and Banking77 names; **trails** on PAWS (−3.4).
- **After a task fine-tune with soft targets, the two tie:** 0.791 vs 0.789 over 3 seeds.
- **Calibration is equal** (ECE 0.030 for both after temperatures).
- **LIDM-X is 1.5x slower:** 71 vs 46 ms per 5-question case.

In practice: LIDM-X for zero-shot and few-shot decisions, long states and many or long options. A joint model
is the faster choice for a fully fine-tuned task with a few short options.

**Final checkpoints:**
| Checkpoint | Use |
|---|---|
| `checkpoints/u-s3a-lidm/last.pt` | general model, with `temperatures.json` |
| `checkpoints/u-s2-lidm/last.pt` | stage 2, the base for task fine-tunes |
| `checkpoints/u-cs-s{0,1,2}-lidm/best.pt` | typed-decisions fine-tunes |

Full results: [docs/RESULTS.md](docs/RESULTS.md), section "UltraBERT-380M retrain".

## Documents

- [docs/GOALS.md](docs/GOALS.md): goals, success criteria and how the final model scores against them.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): what is built (LIDM-X, encoders, head, losses, calibration) and
  where it departs from the design.
- [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md): stages, recipes, decision rules and VRAM.
- [docs/RESULTS.md](docs/RESULTS.md): every result, in date order, with a summary at the top.
- [docs/BACKLOG.md](docs/BACKLOG.md): what was tried, what is still open.
- Snapshots: [docs/DESIGN.md](docs/DESIGN.md) (initial design doc), [docs/DATASETS.md](docs/DATASETS.md) (dataset
  survey) and [docs/HANDOFF.md](docs/HANDOFF.md) (original handoff).
- Research reports: [reports/](reports/), covering late-interaction architectures, label descriptions and
  zero-shot generalisation.

## Environment

Python 3.13, managed with `uv`. Dev machine: RTX 4070 SUPER (12 GB), WSL2.

```bash
uv sync                 # create/refresh .venv
uv run pytest           # 45 tests; GPU tests check LIDM-X against Hugging Face's forward (ModernBERT, UltraBERT)
scripts/mlflow_ui.sh    # every run is tracked in MLflow (mlruns/), http://localhost:5000
```

Key libraries: torch, transformers (5.x, native UltraBERT), peft (LoRA), datasets, laya (baseline and joint
trainer), scikit-learn, scipy.

## Reproduce the production model

Data (all training sources commercial-clean; evaluation-only sets are marked in the scripts):

```bash
uv run python scripts/prepare_stage1.py              # data/stage1_{train,val}.jsonl
uv run python scripts/prepare_stage1b.py             # label-variety mix + held-out label sets
uv run python scripts/prepare_stage2.py              # data/stage2/ (decision mix + label-suite eval sets)
uv run python scripts/prepare_typed_decisions.py     # data/td/ (typed-decisions train/dev/test, soft gold, Laya rows)
uv run python scripts/prepare_stage3.py --dices <dir with the two DICES csv files>   # data/stage3/ (3a)
uv run python scripts/prepare_minimal_pairs.py       # data/minpairs/ (VitaminC pairs, PAWS eval)
uv run python scripts/prepare_stage1p.py             # data/stage1p/ (production stage 1: clean, no CLINC150)
uv run python scripts/make_laya_base.py              # checkpoints/laya-ultra-base (joint baseline start)
```

The DICES CSVs come from <https://github.com/google-research-datasets/dices-dataset> (CC BY 4.0).

Training and evaluation, both models, about 34 h on the dev GPU. The chain has a hard time limit per step and
logs to `logs/ultra/summary.log`:

```bash
scripts/run_ultra.sh                 # smoke tests, stage 1, stage 2, evaluations, 3a, soft 2c x 3 seeds
RESUME=1 scripts/run_ultra.sh        # after a pause: continue LIDM-X stage 1 from its last.pt
uv run python scripts/summarize_ultra.py   # LIDM-X vs joint, task by task, paired 95% CIs
uv run python scripts/summarize_seeds.py   # typed decisions after soft 2c, per seed group
```

Single commands:

```bash
# train (cls.train): --option-attn state = LIDM-X; --soft-targets; --resume <last.pt>
uv run python -m cls.train --run B --stage1 --encoder dmis-lab/UltraBERT-380M --encoder-lora 16 \
    --option-attn state --data data/stage1p/train.jsonl --val data/stage1b_val.jsonl --name u-s1-lidm
# evaluate
uv run python scripts/eval_typed_decisions.py lidm --ckpt checkpoints/u-cs-s0-lidm/best.pt --name u-cs-s0-lidm
uv run python scripts/eval_context_suite.py lidm --ckpt checkpoints/u-s2-lidm/last.pt --name u-s2-lidm
uv run python scripts/eval_context_suite.py lidm --ckpt checkpoints/u-s2-lidm/last.pt --name u-s2-lidm \
    --items data/stage2/eval_heldout_sources.jsonl data/stage2/eval_banking77_names.jsonl \
            data/stage2/eval_banking77_desc.jsonl data/stage2/eval_clinc150.jsonl
uv run python scripts/eval_soft_labels.py lidm --ckpt checkpoints/u-s3a-lidm/last.pt --name u-s3a-lidm
uv run python scripts/fit_temperatures.py checkpoints/u-s3a-lidm/last.pt      # per-deployment temperatures
uv run python scripts/eval_abstain_confidence.py --lidm checkpoints/u-s2-lidm/last.pt
uv run python scripts/profile_latency.py --ckpt checkpoints/u-cs-s0-lidm/best.pt   # encoder vs head, LoRA merged
```

Export the general model for the Hugging Face Hub: a self-contained folder with custom code, verified before any
upload (RESULTS.md, "Hub export"):

```bash
uv run python scripts/export_hub.py     # dist/lidm-x-ultrabert-380m (code: hub/lidmx/, model card: hub/lidmx/README.md)
uv run python scripts/verify_hub.py     # loads it as users will, without this repo; compares with the evaluated model
```

Earlier milestones each have their own scripts, listed in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md):
- M0 baselines: `scripts/run_m0_all.sh`, `scripts/report.py`;
- M1 and stage 1 on ModernBERT;
- the ModernBERT LIDM-X chains: `run_stage2_lidmx.sh`, `run_soft2c.sh`, `run_stage3.sh`, `run_fair_checks.sh`,
  `run_minpairs.sh`.
