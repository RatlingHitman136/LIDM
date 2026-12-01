"""Typed-decisions results across seeds: accuracy, Brier vs the soft gold, and ECE after one temperature per question
type fitted on each run's own dev predictions (<run>-dev.json); mean and spread per group, plus the paired accuracy
difference between two groups seed by seed.

    uv run python scripts/summarize_seeds.py
"""
import json

import numpy as np
from scipy.optimize import minimize_scalar

from cls.metrics import ece
from cls.tracking import ROOT
from cls.train import read_jsonl

D = ROOT / "artifacts" / "typed_decisions"
GROUPS = {"LIDM-X, soft 2c": ["s2xcs-lidm", "s2xcs-s1-lidm", "s2xcs-s2-lidm"],
          "Laya, soft 2c": ["s2cs-laya", "s2cs-laya-s1", "s2cs-laya-s2"],
          "LIDM-X, 3a + soft 2c": ["s3acs-lidm"], "LIDM-X, hard 2c": ["s2xc-lidm"], "Laya, hard 2c": ["s2c-laya"],
          "UltraBERT LIDM-X, soft 2c": [f"u-cs-s{s}-lidm" for s in range(3)],
          "UltraBERT joint (Laya arch.), soft 2c": [f"u-cs-s{s}-laya" for s in range(3)]}
PAIRS = [("LIDM-X, soft 2c", "Laya, soft 2c"), ("UltraBERT LIDM-X, soft 2c", "UltraBERT joint (Laya arch.), soft 2c")]
TYPE = {(it["case"], it["qid"]): it for s in ("dev", "test") for it in read_jsonl(ROOT / "data" / "td" / f"{s}.jsonl")}


def calibrated(run):
    dev, test = (json.loads((D / f"{run}{x}.json").read_text())["predictions"] for x in ("-dev", ""))
    temps = {}
    for t in ("choice", "noul", "score"):
        P = [(np.log(np.clip(p["probs"], 1e-9, 1)), p["gold"]) for p in dev if TYPE[(p["case"], p["qid"])]["type"] == t]
        temps[t] = minimize_scalar(lambda s, P=P: -np.mean([(lp / s)[g] - np.log(np.exp(lp / s).sum()) for lp, g in P]),
                                   bounds=(0.05, 20), method="bounded").x
    conf, corr = [], []
    for p in test:
        z = np.log(np.clip(p["probs"], 1e-9, 1)) / temps[TYPE[(p["case"], p["qid"])]["type"]]
        q = np.exp(z - z.max())
        conf.append(q.max() / q.sum())
        corr.append(int(np.argmax(q) == p["gold"]))
    return ece(np.array(conf), np.array(corr, float)), np.array(corr)


rows = {}
for g, runs in GROUPS.items():
    runs = [r for r in runs if (D / f"{r}.json").exists() and (D / f"{r}-dev.json").exists()]
    if not runs:
        continue
    m = [json.loads((D / f"{r}.json").read_text())["metrics"] for r in runs]
    cal = [calibrated(r) for r in runs]
    rows[g] = {"runs": runs, "correct": [c for _, c in cal]}
    acc, brier, e = np.array([x["accuracy"] for x in m]), np.array([x["brier_soft"] for x in m]), np.array([c for c, _ in cal])
    sd = lambda v: f" ± {v.std(ddof=1):.3f}" if len(v) > 1 else ""
    print(f"| {g} ({len(runs)} seed{'s' if len(runs) > 1 else ''}) | {acc.mean():.3f}{sd(acc)} | {brier.mean():.3f}{sd(brier)} | {e.mean():.3f}{sd(e)} |")
for ga, gb in PAIRS:
    a, b = rows.get(ga), rows.get(gb)
    if a and b:
        diffs = [ca.mean() - cb.mean() for ca, cb in zip(a["correct"], b["correct"])]
        print(f"\n{ga} − {gb}, seed by seed: {', '.join(f'{100 * d:+.1f}' for d in diffs)} -> mean {100 * np.mean(diffs):+.1f}")
