# LIDM-X: a two-pass decision model against a joint encoder

Status: 2026-11-26. Sections 2-6 cover the ModernBERT-large work; section 7 covers the production retrain on
UltraBERT-380M. That retrain is the cleanest comparison: both models start from the same bare encoder and see the same
data. Details and every table: `docs/RESULTS.md`.

## 1. Bottom line

**On UltraBERT-380M, from the same bare encoder and data (section 7):**
- **After stage 2, LIDM-X beats the joint baseline (Laya's architecture) on 12 of 18 evaluations**, by 3 to 22
  points. It wins on reading comprehension (RACE +12, SQuAD 2.0 +8, BoolQ +7), on new schemas without a task
  fine-tune (typed decisions +4.7), and on many options (13-40 options +22). It ties on 4 and trails on PAWS (−3.4)
  and When2Call (−2.2, within noise).
- **After a task fine-tune with soft targets, the two tie** on typed decisions: 0.791 vs 0.789, +0.2 [−1.0, +1.4]
  over 3 seeds. LIDM-X's advantage is in zero-shot use and on reading, long and many options, not in a fully
  fine-tuned 2-4-option task.
- **LIDM-X is 1.5x slower:** 71 vs 46 ms per 5-question case.
- **The released Laya's PAWS strength came from its own pretraining.** The same architecture trained from the bare
  encoder scores 0.691, against 0.894 for the released Laya.

**On ModernBERT-large, against models built on the released Laya checkpoint (sections 2-6):**
- **LIDM-X matches or beats Laya on the same backbone and data** at what the project set out to test. With soft
  targets for both and 3 seeds each, it scores 0.792 ± 0.001 vs 0.781 ± 0.001 on typed decisions (+1.1). On new
  schemas without a task fine-tune it scores 0.550 vs 0.503 (+4.7). Calibration ends in a tie (calibrated ECE
  0.024 vs 0.026).
- **Its clear lead is many and long options.** On Banking77 with 77 `name: description` options it scores 0.627, vs
  0.360 for Laya and 0.229 for Laya given a 2,048-token option budget. The lead comes from the architecture, not a
  budget setting. It also leads on reading comprehension: RACE +10, QuAIL +9.
- **Laya keeps three advantages:**
  - it is faster: 42 vs 67 ms per 5-question case, or 63 ms with LIDM-X's encoder adapter merged;
  - it is better with many short options (13-40 options: 0.300 vs 0.286);
  - it is better on fine word-level contrasts (PAWS 0.894 vs 0.752; VitaminC until both trained on minimal pairs).
- **A plain bi-encoder still wins intent matching with names** (bge on Banking77 names 0.696 vs 0.625). An external
  retrieval prior added at inference cannot be tuned to help there without hurting elsewhere.

## 2. Architecture

LIDM scores each option by reading the state and the option in two encoder passes, then combining them in a
small fusion head:

- **Pass A** reads `[CLS] state [SEP] question [SEP]` once per question.
- **Pass B** reads each option.
- The **fusion head** (2 blocks: self-attention over the options, cross-attention to pass A) scores each option's
  marker token.

The original LIDM kept the two passes apart until the head (a "late split"). That lost 8 points on the tasks that
need the option read against the state.

**LIDM-X** (`--option-attn state`) closes the split inside the encoder. At every layer, each option token attends
to its own question's pass-A keys and values plus its own tokens:

- **Pass A is unchanged.** It never sees the options, so its states can be shared by every option of the question.
- **One encoder row per option**, attending to [pass-A K/V of that layer ; own tokens]. Options never attend to
  each other inside the encoder, only in the head.
- **Every option starts at position len(A).** Scores therefore do not depend on option order. Local layers keep
  the encoder's own window on these positions.
- **The encoder's own weights, plus LoRA (r = 16).** The model is equal to one packed pass `[A; option]` with a
  mask, and is tested layer by layer against Hugging Face's forward for ModernBERT and UltraBERT
  (`tests/test_lidmx.py`).

| | Laya (joint) | LIDM (late split) | LIDM-X |
|---|---|---|---|
| state reads options | yes | no | no |
| options read the state | yes, in one shared sequence | only in the head | at every layer |
| options compete for one sequence budget | yes | no | no |
| cost per question | one sequence | A + each option alone | A + each option x len(A) |

Variants tried and dropped:
- **LIDM-DJ** (top 7 layers joint per option, two-way): −10.3 on the primary metric. Options that spend 21 layers
  blind to the state are the problem, not the missing state-reads-option direction.
- **A looped head:** 1, 2 and 4 loops agree to the third decimal.

## 3. Training recipe

1. **Stage 1, label reading, one pass, LoRA plus the head.** The adopted ModernBERT model started from the
   original stage-1 mix: synthetic task hypotheses, UTCD, label NLI and NLI. The production retrain uses the
   label-variety mix instead (section 7): refinedweb categories and statements added, about 700k distinct option
   strings.
2. **Stage 2, decisions:** a commercial-clean mix of 134,621 questions from 365 label sources, trained on hard
   labels.
3. **3a, general model only:** soft labels from human votes (GoEmotions rater shares, DICES), lr 1e-5, 25% replay.
   It brings GoEmotions Brier from 0.231 to 0.070 and DICES from 0.152 to 0.061, and halves typed-decisions ECE.
   Applied before a task fine-tune it costs 1.75 points, so per-task models skip it.
4. **2c, per task:** a fine-tune with **soft targets**, the single biggest gain. Typed decisions: 0.774 → 0.793
   accuracy; Brier vs soft gold 0.261 → 0.049, below the published soft-trained Laya-TD (0.062).
5. **Temperatures:** one per question type × option-count bucket. General temperatures give a ~10% ECE gain.
   Temperatures fitted per deployment on its own held-out cases go further: 0.163 → 0.026.
6. **Abstain by confidence, not by an option.** An abstain option ("don't know", "neutral") carries a learned
   prior whose trigger wording flips between runs (CondaQA 0.58 vs 0.23 with two wordings). Answering from the real
   options instead adds +6.9 on CondaQA and +2.5 on ANLI.

## 4. Results on ModernBERT-large (same backbone, same data)

| Task | Laya | LIDM (late split) | **LIDM-X** |
|---|---|---|---|
| typed decisions, unseen schemas (after stage 2) | 0.503 | 0.520 | **0.550** |
| typed decisions, soft 2c, 3 seeds | 0.781 | | **0.792** |
| Banking77, 77 names | 0.547 | 0.434 | **0.625** (bge 0.696) |
| Banking77, 77 descriptions | 0.360 (0.229 at 2,048 tokens) | 0.473 | **0.627** |
| 40 held-out label sets | 0.571 | 0.553 | **0.594** |
| 13-40 options | **0.300** | 0.207 | 0.286 |
| RACE / QuAIL | 0.505 / 0.544 | 0.458 / 0.540 | **0.607 / 0.631** |
| When2Call | 0.135 | 0.374 | **0.380** |
| VitaminC, before / after minimal pairs | **0.768** / **0.873** | 0.696 | 0.708 / 0.856 |
| PAWS (evaluation only), before / after minimal pairs | **0.894 / 0.904** | | 0.752 / 0.785 |
| ANLI | **0.441** | 0.429 | 0.412 |
| ms per 5-question case | **42** | 64 | 67 (63 merged) |

**Minimal pairs.** VitaminC claim pairs whose evidence revision flips the label, plus equal stage-2 replay, run as
one more pass for both models. They close the VitaminC gap and leave pair consistency equal: 0.722 vs 0.724 of pairs
with both revisions right, where LIDM-X started 20 points lower. The VitaminC gap was data, not architecture. As a
late hard pass it costs LIDM-X 2-4.5 points of reading, so minimal pairs now go into stage 1.

## 5. What did not work

| Idea | Result |
|---|---|
| LIDM-DJ: top layers joint per option | −10.3 on the primary metric; rejected |
| Looped fusion head | no change at 1, 2 or 4 loops |
| Stage 1 in LIDM-X form (vs the old stage 1) | Banking77 +19 after stage 1; stage 2 erases the difference |
| A soft or replay second stage-2 pass | 0 on typed decisions; −2.5 to −3.5 on reading |
| Descriptions on abstain options | shifts abstention in model- and wording-dependent directions |
| 3a before the task fine-tune | −1.75 accuracy |
| Retrieval prior blended at inference (bge, UltraBERT-Embed) | +3 to +6 on intent labels, −2 to −5 on other label sets and reading |
| Laya with a larger option budget | worse on long options (0.360 → 0.229) |

## 6. Caveats

- **Seeds:** stage 2 itself ran once per model; seeds vary only the 2c fine-tune, with a spread of ±0.1 point.
- **Laya's prior training:** the released Laya checkpoint was trained by its authors on a mixture we do not know,
  so PAWS and similar tasks are not clean transfer tests for it. The UltraBERT retrain resolves this by starting both
  models from the bare encoder.
- **Baseline settings:** the UltraBERT joint baseline runs Laya's trainer at Laya's own defaults, which were tuned for
  fine-tuning an already trained Laya. Neither model got a learning-rate search at that stage.
- **CLINC150:** the ModernBERT stage 1 contained CLINC150 training data, so CLINC150 numbers for those runs are not
  zero-shot.
- **Latency:** pass A is re-encoded for every question of a case. Encoding the state once per case needs a
  retrained model with a shared state.

## 7. Production retrain on UltraBERT-380M

`scripts/run_ultra.sh`, logs in `logs/ultra/`. Both models start from bare `dmis-lab/UltraBERT-380M` (Apache-2.0)
and see the same data at every stage:

- **LIDM-X:** ported to UltraBERT's separate q/k/v projections, RMSNorm and SwiGLU. The head is initialised from
  the top encoder layers, with a SwiGLU feed-forward.
- **Joint baseline:** Laya's own architecture and trainer, placed on UltraBERT (`scripts/make_laya_base.py`).
- **Stage 1 data:** `data/stage1p`, 489,713 questions (`scripts/prepare_stage1p.py`):
  - commercial-clean only, with label-nli rows marked commercial and dropped UTCD parts of unknown licence and FEVER;
  - CLINC150 removed and its labels banned, so it is now a zero-shot test;
  - VitaminC minimal pairs folded in;
  - abstain options paraphrased, with the evaluation wordings held out.
- **Order:** stage 1 → stage 2 hard → evaluation → 3a (LIDM-X general model) → soft 2c, 3 seeds per model.
- **Training time:** LIDM-X stage 1 took about 14 h and the joint baseline's 7 h; stage 2 took 2 h 23 min and
  2 h 07 min.

**After stage 2** (paired 95% CI by resampling questions):

| Task | Joint baseline | **LIDM-X** | LIDM-X − joint |
|---|---|---|---|
| typed decisions, unseen schemas | 0.550 | **0.598** | +4.7 [+2.3, +7.2] |
| RACE / QuAIL | 0.580 / 0.629 | **0.704 / 0.688** | +12.4 / +5.9 |
| BoolQ / SQuAD 2.0 / PubMedQA | 0.771 / 0.681 / 0.638 | **0.839 / 0.762 / 0.700** | +6.8 / +8.1 / +6.2 |
| CondaQA / ANLI | 0.539 / 0.410 | **0.618 / 0.480** | +7.9 / +7.0 |
| 40 held-out label sets / 13-40 options | 0.599 / 0.226 | **0.649 / 0.447** | +5.0 / +22.1 |
| Banking77 descriptions / CLINC150 (now zero-shot) | 0.625 / 0.697 | **0.671 / 0.727** | +4.6 / +3.0 |
| VitaminC / its pairs / WANLI / Banking77 names | 0.837 / 0.837 / 0.659 / 0.653 | 0.847 / 0.832 / 0.661 / 0.642 | ties |
| PAWS / When2Call | **0.691** / 0.365 | 0.657 / 0.343 | −3.4 / −2.2 (n.s.) |

**After soft 2c on typed decisions, 3 seeds per model:**

| | Accuracy | Brier vs soft gold | Calibrated ECE | ms per case |
|---|---|---|---|---|
| LIDM-X | 0.791 ± 0.009 | **0.045** | 0.030 | 71 |
| Joint baseline | 0.789 ± 0.002 | 0.049 | 0.030 | **46** |

**Other findings:**
- **UltraBERT and the cleaner stage 1 help.** They lift LIDM-X over its ModernBERT version almost everywhere after
  stage 2: typed decisions 0.551 → 0.598, RACE +10, ANLI +7, held-out label sets +5.5, 13-40 options +16.
- **3a again teaches the trained vote distributions:** GoEmotions Brier 0.197 → 0.066, DICES 0.155 → 0.049. It again
  does not transfer to NLI disagreement (ChaosNLI 0.150 → 0.178).
- **Abstain by confidence helps where the abstain wording is unfamiliar.** CondaQA's "don't know" was kept out of
  training, and answering by confidence gains +4 to +5 there (+10 for the joint baseline). ANLI barely moves
  (+0.6). It costs 4-5 points on VitaminC, whose "not enough information" option is now part of stage 1. So keep an
  abstain option whose wording was trained, and use confidence for unfamiliar ones.
- **The task fine-tune costs some minimal-pair consistency.** The share of VitaminC pairs with both versions right
  drops 7 points for LIDM-X and 3 for the joint baseline. Task fine-tunes that need such contrasts should replay
  stage-1 minimal pairs.

**What this means for deployment:**
- Choose LIDM-X for zero-shot or few-shot decisions, reading-heavy states, and many or long options.
- For a fully fine-tuned task with a few short options, the joint model is equally accurate and 1.5x faster.
