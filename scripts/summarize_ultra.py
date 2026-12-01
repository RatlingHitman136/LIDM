"""UltraBERT-380M retrain: LIDM-X vs the same-backbone joint baseline (Laya's architecture), task by task, with a paired
95% CI by resampling questions; ModernBERT-large runs as reference columns.

    uv run python scripts/summarize_ultra.py [--x u-s2-lidm --j u-s2-laya --ref-x s2x-lidm --ref-j s2-laya]
"""
import argparse
import json

import numpy as np

from cls.tracking import ROOT
from cls.train import read_jsonl

ap = argparse.ArgumentParser()
ap.add_argument("--x", default="u-s2-lidm")
ap.add_argument("--j", default="u-s2-laya")
ap.add_argument("--ref-x", default="s2x-lidm")
ap.add_argument("--ref-j", default="s2-laya")
a = ap.parse_args()
A = ROOT / "artifacts"


def tasks(kind, name):
    f = A / kind / f"{name}.json"
    return json.loads(f.read_text())["tasks"] if f.exists() else {}


def runs(name):
    out = {**tasks("context_suite", name), **tasks("label_suite", name), **tasks("label_suite", f"{name}-minpairs")}
    heldout = out.get("eval_heldout_sources")
    if heldout:  # the many-options slice of the held-out label sets
        n = [len(it.get("criteria") or [0, 0]) for it in read_jsonl(ROOT / "data" / "stage2" / "eval_heldout_sources.jsonl")]
        c = [x for x, k in zip(heldout["correct"], n) if 13 <= k <= 40]
        out["heldout, 13-40 options"] = {"accuracy": float(np.mean(c)), "correct": c}
    return out


def diff(x, y, n=2000):
    x, y = np.array(x), np.array(y)
    i = np.random.default_rng(0).integers(0, len(x), (n, len(x)))
    d = (x[i] - y[i]).mean(1)
    return f"{100 * (x.mean() - y.mean()):+.1f} [{100 * np.percentile(d, 2.5):+.1f}, {100 * np.percentile(d, 97.5):+.1f}]"


X, J, RX, RJ = (runs(n) for n in (a.x, a.j, a.ref_x, a.ref_j))
print(f"| Task | {a.j} | {a.x} | X − joint [95% CI] | ModernBERT: {a.ref_j} / {a.ref_x} |")
print("|---|---|---|---|---|")
for t in X:
    if t in J:
        ref = " / ".join(f"{r[t]['accuracy']:.3f}" if t in r else "–" for r in (RJ, RX))
        print(f"| {t} | {J[t]['accuracy']:.3f} | {X[t]['accuracy']:.3f} | {diff(X[t]['correct'], J[t]['correct'])} | {ref} |")
for name in (a.j, a.x):
    f = A / "typed_decisions" / f"{name}.json"
    if f.exists():
        m = json.loads(f.read_text())["metrics"]
        print(f"typed decisions harness {name}: acc {m['accuracy']:.3f} brier {m['brier_soft']:.3f} ece {m['ece']:.3f} "
              f"ms/case {m['latency_ms_per_case_p50']:.1f}")
for name, r in ((a.j, J), (a.x, X)):
    if "eval_vitaminc_pairs" in r:
        c = np.array(r["eval_vitaminc_pairs"]["correct"]).reshape(-1, 2)
        print(f"VitaminC pairs, both revisions right, {name}: {c.all(1).mean():.3f}")
