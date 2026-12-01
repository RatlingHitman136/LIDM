---
license: apache-2.0
language:
- en
library_name: transformers
base_model: dmis-lab/UltraBERT-380M
tags:
- zero-shot-classification
- decision-model
- typed-decisions
- calibration
- custom_code
datasets:
- MoritzLaurer/synthetic_zeroshot_mixtral_v0.1
- tasksource/zero-shot-label-nli
- nyu-mll/multi_nli
- stanfordnlp/snli
- alisawuffles/WANLI
- tals/vitaminc
- claritylab/utcd
- n4ze3m/typed-decisions-synth
- ZefanCai/Open-Jev
- tasksource/tasksource-jev
- nvidia/HelpSteer2
- google/civil_comments
- nvidia/Aegis-AI-Content-Safety-Dataset-2.0
- google-research-datasets/go_emotions
---

# LIDM-X (UltraBERT-380M)

A zero-shot **typed-decision model**. Given a state (text or JSON), a question, and candidate options written in
natural language, it returns a probability for each option in one encoder pass, with no text generation. It handles
three question types:

| Type | Options | Answer |
|---|---|---|
| `choice` | any option texts, e.g. `"refund: the customer wants their money back"` | the option |
| `noul` | none, it's a yes/no question | `True` / `False` |
| `score` | ordered levels, lowest first | the level |

The probabilities are calibrated: temperatures fitted on held-out questions are applied by default.

LIDM-X reads the state and the question once (pass A). It reads each option separately (pass B), and every
option token attends to the state's keys and values at every encoder layer. So options never compete for one
sequence budget, long option descriptions are fine, and option order does not change the scores.

**Strongest at:**
- zero-shot decisions on new schemas;
- reading-heavy states;
- many options or long option descriptions.

**Fine-tune it** if you have labelled data for one fixed task with a few short options.

## Usage

Requires `transformers` with native UltraBERT support (tested with 5.22.1) and `torch`.

The model has its own API (`decide` / `predict` below). It does **not** work with
`pipeline("zero-shot-classification")`, and the Hub's hosted widget cannot run it (custom code).

```python
import torch
from transformers import AutoModel, AutoTokenizer

repo = "ratlinghitman/lidm-x-ultrabert-380m"
tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
model = AutoModel.from_pretrained(repo, trust_remote_code=True, dtype=torch.bfloat16).to("cuda").eval()

state = {"ticket": "My card was charged twice for the same order #4411.", "customer_tier": "gold"}
answers = model.decide(tok, state, [
    {"type": "choice", "instructions": "Which team should handle this ticket?",
     "criteria": ["billing: payments, charges and refunds", "shipping: delivery and tracking",
                  "tech support: app and account problems"]},
    {"type": "noul", "instructions": "Does the customer report a duplicate charge?"},
    {"type": "score", "instructions": "How urgent is this ticket?", "criteria": ["low", "medium", "high"]},
])
for a in answers:
    print(a["answer"], round(a["confidence"], 3), a["probs"])
```

- **`decide(tok, state, questions)`:** one state, several questions. A dict or list state is serialised as JSON.
- **`predict(tok, items)`:** a batch of `{"state", "type", "instructions", "criteria"}` items with different
  states.
- **Return value:** each answer is `{"probs", "index", "answer", "confidence"}`.
- **Options:** write them as `"name: description"` when a description helps; the model was trained on both forms.
- **Raw outputs:** `calibrated=False` returns raw probabilities. Use the calibrated ones for confidence thresholds.
  For your own task, refit temperatures on a few hundred labelled questions.
- **Abstaining:** for an "I don't know" decision, prefer answering from the real options and routing
  low-confidence cases, instead of adding a "don't know" option. Abstain options whose wording the model never saw
  get a wording-dependent prior. "neutral" and "not enough information" were trained and work as options.
- **Precision:** fp32 on CPU, or the default fp32 load on GPU (bf16 autocast), matches the bf16-loaded model on 99%
  of answers.
- **Memory:** pass B runs one encoder row per (question, option). With many options or long states, lower
  `batch_size` (default 16 questions).

## How it works

- **Pass A:** `<start> state <sep> question`, up to 1,024 tokens.
- **Pass B:** `<start> <mask> option`, up to 128 tokens per option. Options start at position len(pass A) and
  attend to [pass-A keys and values of the same layer ; their own tokens], never to other options. Local layers keep
  UltraBERT's ±128 window on these positions.
- **Head:**
  - a softmax mix over each pass's 24 layers (each layer LayerNormed);
  - a 2-block fusion head: self-attention over a question's option tokens, cross-attention to pass A, SwiGLU;
  - a linear scorer at each option's `<mask>` marker, plus a learned weight times the cosine between the pooled
    state and the pooled option.
- **Weights:** UltraBERT-380M with its LoRA adapters (r=16) merged in, plus the fusion head: 413M parameters in all.

## Training

All training data was chosen for commercial use. Every source was checked, and rows or parts with unclear or
non-commercial licences were dropped.

| Stage | Data | Licence |
|---|---|---|
| 1. Label reading (489,713 questions, 1 pass) | synthetic zero-shot texts and RefinedWeb categories / statements (MoritzLaurer/synthetic_zeroshot_mixtral_v0.1) | Apache-2.0 |
| | label-NLI rows marked commercial (tasksource/zero-shot-label-nli) | per row |
| | MNLI; SNLI; WANLI | OANC / CC BY / CC BY-SA 3.0; CC BY-SA 4.0; CC BY 4.0 |
| | UTCD parts: GoEmotions, DBpedia, SLURP, SGD (claritylab/utcd) | Apache-2.0, CC BY-SA 3.0, CC BY 4.0, CC BY-SA 4.0 |
| | VitaminC minimal pairs: one claim, two evidence revisions with different answers | CC BY-SA 3.0 |
| 2. Decisions (134,621 questions, 1 pass, hard labels) | typed-decisions-synth; Open-Jev; tasksource-jev rows marked commercial; HelpSteer2; Civil Comments; Aegis 2.0 | MIT; CC0; per row; CC BY 4.0; CC0; CC BY 4.0 |
| 3a. Human vote distributions (soft targets, lr 1e-5) | GoEmotions rater shares; DICES (P(unsafe) from rater votes); 25% stage-2 replay | Apache-2.0; CC BY 4.0 |
| Temperatures | 6,000 held-out questions (Open-Jev calibration split, tasksource-jev validation, stage-2 dev) | as above |

Stage 1 data details:
- **Paraphrased abstain options:** NLI "neutral" and VitaminC "not enough information" are drawn from 8 wordings
  each.
- **Banned labels:** Banking77 and CLINC150 label names are never used as options.

Recipe: encoder LoRA r=16 on all attention and MLP projections, plus the fusion head (initialised from UltraBERT's
top layers). AdamW, lr 1e-4 (stages 1-2), batch 128 (stage 1) / 32 (later stages). Trained on one RTX 4070 SUPER
in about 18 h.

**Never trained on, used only for evaluation:**
- Banking77 and CLINC150;
- typed-decisions (LocalLLaMA/typed-decisions);
- RACE, QuAIL, BoolQ, PubMedQA, SQuAD 2.0, CondaQA, ANLI, When2Call;
- ChaosNLI, PAWS and SST-5.

WANLI and VitaminC *are* in training, as listed above.

## Evaluation

Zero-shot results for this checkpoint. Every task below is held out of training except WANLI and VitaminC. ECE is
reported raw → with the bundled temperatures.

| Task | Questions | Accuracy | ECE |
|---|---|---|---|
| typed-decisions test, unseen schemas (choice / yes-no / score) | 2,000 | 0.592 [0.566, 0.618] | 0.062 → 0.076 |
| RACE (reading comprehension) | 1,000 | 0.700 | 0.035 → 0.068 |
| QuAIL (reading comprehension) | 1,000 | 0.674 | 0.064 → 0.117 |
| BoolQ | 1,000 | 0.834 | 0.038 → 0.025 |
| SQuAD 2.0, is the question answerable? | 1,000 | 0.760 | 0.081 → 0.037 |
| PubMedQA | 1,000 | 0.677 | 0.078 → 0.147 |
| CondaQA (negation) | 1,000 | 0.622 | 0.041 → 0.096 |
| ANLI | 1,000 | 0.457 | 0.264 → 0.192 |
| WANLI (in training) | 1,000 | 0.670 | 0.130 → 0.075 |
| VitaminC (in training) | 1,000 | 0.841 | 0.034 → 0.044 |
| When2Call (tool use) | 1,000 | 0.340 | 0.247 → 0.161 |
| 40 held-out label sets (40 sources) | 3,209 | 0.640 | |
| ↳ questions with 13-40 options | 217 | 0.442 | |
| Banking77, all 77 intent names as options | 1,000 | 0.633 | |
| Banking77, 77 `name: description` options | 1,000 | 0.664 | |
| CLINC150, all 150 intent names as options | 1,000 | 0.686 | |
| VitaminC test pairs, both evidence revisions | 1,000 | 0.827 | |
| PAWS (paraphrase vs word swap) | 1,000 | 0.631 | |

**Calibration and human disagreement:**
- **Temperatures:** across the 11 context tasks the bundled temperatures reduce mean ECE 0.098 → 0.094 and Brier
  0.478 → 0.471. They help most where the raw model is overconfident (When2Call, ANLI, SQuAD 2.0) and hurt slightly
  where it is already calibrated (RACE, QuAIL, PubMedQA). Refit on your own task when you can.
- **Match to human vote distributions (Brier vs vote shares):** GoEmotions 0.066 and DICES 0.049. These are held-out
  items from the training sources; before the vote stage they were 0.197 and 0.155. NLI disagreement (ChaosNLI) is
  not learned: 0.178.

**Compared with a joint encoder on the same backbone.** Laya's single-sequence architecture was trained from the
same bare UltraBERT-380M on the same stage-1 and stage-2 data, and both models were compared after stage 2:
- this architecture led on 12 of 18 tasks, for example typed decisions 0.598 vs 0.550, RACE 0.704 vs 0.580 and
  questions with 13-40 options 0.447 vs 0.226;
- it tied on 4 and trailed on PAWS (0.657 vs 0.691);
- after both were fine-tuned on typed-decisions train with soft targets, they tied (0.791 vs 0.789).

**Speed** (one RTX 4070 SUPER, `decide` on 5-question typed-decisions cases):
- 36 ms per case loaded in bf16 (1.6 GB of GPU memory);
- 42 ms per case with the default fp32 load (3.7 GB).

## Limitations

- **English only.**
- **Latency** grows with options × state length: pass B runs one row per option, and pass A is encoded again for
  each question of a call.
- **Short intent names:** a plain bi-encoder is as good or better on short intent names. bge-base scores 0.63-0.70
  on the same Banking77 questions, depending on setup.
- **Word-order paraphrases** (PAWS) are a weak spot.
- **Typed-decisions schemas without fine-tuning:** about 0.59. A fine-tune with soft targets on ~1,000 cases
  reaches ~0.79.
- **Safety:** trained on DICES / Aegis / Civil Comments signals, but not a safety classifier by itself.
- **Abstain options:** see the abstaining note under "Usage".
- **Single training run:** one seed per stage.

## Licence and attribution

The weights are released under Apache-2.0, as is the base model
[dmis-lab/UltraBERT-380M](https://huggingface.co/dmis-lab/UltraBERT-380M). Training data includes material under
CC BY 4.0 (WANLI, SLURP, HelpSteer2, Aegis 2.0, DICES) and CC BY-SA (SNLI, VitaminC, DBpedia, SGD, parts of MNLI).
Their authors are credited in the table above.
