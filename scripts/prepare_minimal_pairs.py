"""Step 3: minimal-pair training data (one changed fact flips the answer). From VitaminC train (CC BY-SA 3.0): per
sampled claim, two rows whose evidence revisions carry different labels, as supports / refutes / not-enough-information
choice questions (the context-suite format); plus an equal number of stage-2 questions as replay. Both models get the
same cases: data/minpairs/train.jsonl (LIDM items) and train_laya.jsonl (Laya rows). Evaluation: eval_vitaminc_pairs
(VitaminC test, whole pairs, for pair consistency) and eval_paws (PAWS, evaluation only: word swaps that flip meaning).

    uv run python scripts/prepare_minimal_pairs.py [--cases 12000]
"""
import argparse
import collections
import json
import random

from cls.data import context_suite as cs
from cls.data.typed import _load, to_laya_rows, write_jsonl
from cls.tracking import ROOT

ap = argparse.ArgumentParser()
ap.add_argument("--cases", type=int, default=12000)
a = ap.parse_args()
rng = random.Random(0)


def pairs(split, n):
    ds = _load("tals/vitaminc", None, split)
    by = collections.defaultdict(list)
    for i, (cid, lab) in enumerate(zip(ds["case_id"], ds["label"])):
        by[cid].append((lab, i))
    cases = sorted(c for c, rows in by.items() if len({lab for lab, _ in rows}) > 1)
    out = []
    for c in rng.sample(cases, min(n, len(cases))):
        rows = by[c]
        first = rng.choice(rows)
        second = rng.choice([r for r in rows if r[0] != first[0]])
        for lab, i in (first, second):
            out.append(dict(cs.vitaminc_item(ds[i]), task="minpairs/vitaminc", case=c))
    return out


train = pairs("train", a.cases)
with open(ROOT / "data" / "stage2" / "train.jsonl") as f:
    s2 = f.readlines()
replay = [json.loads(line) for line in rng.sample(s2, len(train))]
mix = train + replay
rng.shuffle(mix)
out = ROOT / "data" / "minpairs"
write_jsonl(mix, out / "train.jsonl")
write_jsonl(to_laya_rows(mix), out / "train_laya.jsonl")
write_jsonl([json.loads(line) for line in rng.sample(s2, 600)], out / "dev.jsonl")  # monitoring only
write_jsonl(pairs("test", 500), out / "eval_vitaminc_pairs.jsonl")
paws = _load("google-research-datasets/paws", "labeled_final", "test")
write_jsonl([{"task": "paws", "type": "noul", "state": f"Sentence 1: {r['sentence1']}\nSentence 2: {r['sentence2']}",
              "instructions": "The two sentences mean the same thing.", "gold": int(r["label"])}
             for r in paws.select(rng.sample(range(len(paws)), 1000))], out / "eval_paws.jsonl")
assert not {it["state"] for it in train} & {it["state"] for it in cs.load_suite(n=1000, tasks=["vitaminc"])["vitaminc"]}
print(f"{len(train)} minimal-pair questions ({len(train) // 2} claims) + {len(replay)} stage-2 replay = {len(mix)} -> {out}")
print("labels:", dict(collections.Counter(it["criteria"][it["gold"]] for it in train)))
