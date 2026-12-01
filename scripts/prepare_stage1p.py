"""Step 4: production stage-1 data (data/stage1p/), from data/stage1b_train.jsonl:
- commercial-clean only: drops UTCD's ag_news, yahoo, emotion, sentiment_tweets_2020 (licence unknown / other) and
  FEVER-NLI (no licence); label_nli is rebuilt from rows marked `commercial` (stage 1b also took `unspecified`);
- CLINC150 removed (utcd/clinc_150) and its 150 label names banned as options everywhere (it becomes a zero-shot
  test, like Banking77);
- VitaminC minimal pairs folded in (data/minpairs/train.jsonl, CC BY-SA 3.0);
- abstain options paraphrased (NLI "neutral", VitaminC "not enough information"), so no single wording carries the
  abstain prior. The evaluation wordings ("don't know", "the text does not say", "maybe") stay out of training.
Writes train.jsonl (LIDM items) and train_laya.jsonl (the same questions as Laya rows); val = data/stage1b_val.jsonl.

    uv run python scripts/prepare_stage1p.py
"""
import collections
import random

from cls.data.banking77 import load_banking77
from cls.data.stage1 import label_nli, make_ban
from cls.data.typed import to_laya_rows, write_jsonl
from cls.tracking import ROOT
from cls.train import read_jsonl

DROP = {"utcd/clinc_150", "utcd/ag_news", "utcd/yahoo", "utcd/emotion", "utcd/sentiment_tweets_2020", "nli/fever",
        "label_nli"}
ABSTAIN = {  # original wording first; one is drawn uniformly per question
    "neutral": ["neutral", "neither", "undetermined", "can't be determined", "the text neither confirms nor contradicts it",
                "it might or might not be true", "not settled by the text", "unclear"],
    "not enough information": ["not enough information", "not enough info", "the evidence is insufficient",
                               "cannot be verified from the text", "neither supports nor refutes", "unverifiable",
                               "the text is silent on this", "undecided"],
}
EVAL_WORDINGS = {"don't know", "the text does not say", "maybe"}
assert not EVAL_WORDINGS & {w for ws in ABSTAIN.values() for w in ws}

rng = random.Random(0)
d = ROOT / "data"
base = [it for it in read_jsonl(d / "stage1b_train.jsonl") if it["task"] not in DROP]
pairs = [it for it in read_jsonl(d / "minpairs" / "train.jsonl") if it["task"] == "minpairs/vitaminc"]
items = base + label_nli(50_000, rng) + pairs

val = read_jsonl(d / "stage1b_val.jsonl")
clinc = read_jsonl(d / "stage2" / "eval_clinc150.jsonl")
protected = {t for v in val if v["task"].startswith("zs/") for t in v["criteria"]}
protected |= set(load_banking77("test").descriptions) | {t for it in clinc for t in it["criteria"]}
banned = make_ban(protected)
out, stats = [], collections.Counter()
for it in items:
    if it["type"] == "choice":
        gold = it["criteria"][it["gold"]]
        if banned(gold):
            stats["dropped: gold is a protected label"] += 1
            continue
        opts = [t for t in it["criteria"] if not banned(t)]
        if len(opts) < 2:
            stats["dropped: < 2 options left"] += 1
            continue
        stats["options removed"] += len(it["criteria"]) - len(opts)
        g = opts.index(gold)
        for i, t in enumerate(opts):
            if t in ABSTAIN:
                opts[i] = rng.choice(ABSTAIN[t])
                stats["abstain options paraphrased"] += opts[i] != t
        it = dict(it, criteria=opts, gold=g)
    out.append(it)
rng.shuffle(out)

clinc_texts = {it["state"].strip().lower() for it in clinc}  # a few generic SLURP utterances recur in CLINC150's test
stats["dropped: CLINC150 test text"] = sum(it["state"].strip().lower() in clinc_texts for it in out)
out = [it for it in out if it["state"].strip().lower() not in clinc_texts]
opts = {t.lower() for it in out for t in it.get("criteria", [])}
assert not opts & {t.lower() for t in protected}, "protected labels in training"
o = d / "stage1p"
write_jsonl(out, o / "train.jsonl")
write_jsonl(to_laya_rows(out), o / "train_laya.jsonl")
print(f"{len(out)} questions -> {o}; dropped sources: {sorted(DROP - {'label_nli'})}")
print(dict(stats))
print(dict(sorted(collections.Counter(it["task"].split("/")[0] for it in out).items())))
