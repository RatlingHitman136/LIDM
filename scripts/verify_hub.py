"""Verify an exported LIDM-X Hub folder (scripts/export_hub.py) before publishing.

1. Check set: typed-decisions test (2,000 questions: choice, yes/no, score), Banking77 with all 77 names, RACE, BoolQ
   and CondaQA from the context suite.
2. The exported folder runs in a subprocess that cannot import this repo (`cls` is blocked), loaded as users will load
   it (AutoModel / AutoTokenizer, trust_remote_code): bf16 predictions raw and calibrated, an fp32 subset, the same
   subset with the options reversed, and a CPU run.
3. The original checkpoint runs through this repo's evaluation path (load_model + encode, bf16, as every reported
   number was produced), then the same model in fp32.
4. Report per set: accuracy, top-answer agreement and probability differences; fp32 exactness; order invariance; CPU.

    uv run python scripts/verify_hub.py --dir dist/lidm-x-ultrabert-380m --ckpt checkpoints/u-s3a-lidm/last.pt
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch

from cls import calibration
from cls.data import context_suite as cs
from cls.tracking import ROOT
from cls.train import encode, load_model, read_jsonl

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="dist/lidm-x-ultrabert-380m")
ap.add_argument("--ckpt", default="checkpoints/u-s3a-lidm/last.pt")
ap.add_argument("--n", type=int, default=300, help="questions per context-suite task and for Banking77")
ap.add_argument("--subset", type=int, default=200, help="questions for the fp32, order and CPU checks")
a = ap.parse_args()
KEYS = ("state", "type", "instructions", "criteria", "gold")

rng = np.random.default_rng(0)
sets = {"typed decisions": read_jsonl(ROOT / "data" / "td" / "test.jsonl"),
        "banking77 (77 names)": read_jsonl(ROOT / "data" / "stage2" / "eval_banking77_names.jsonl")[: a.n],
        **cs.load_suite(n=a.n, tasks=["race", "boolq", "condaqa"])}
items = [{**{k: it[k] for k in KEYS if k in it}, "set": name} for name, v in sets.items() for it in v]
subset = sorted(rng.choice(len(items), a.subset, replace=False).tolist())

HUB = r'''
import json, sys
sys.modules["cls"] = None  # the exported folder must not need this repo
import torch
from transformers import AutoModel, AutoTokenizer
d, items_path, subset, out_path = sys.argv[1], sys.argv[2], json.loads(sys.argv[3]), sys.argv[4]
items = [json.loads(l) for l in open(items_path)]
model = AutoModel.from_pretrained(d, trust_remote_code=True).to("cuda").eval()
tok = AutoTokenizer.from_pretrained(d)
sub = [items[i] for i in subset]
rev = [dict(it, criteria=it["criteria"][::-1]) if it["type"] == "choice" else it for it in sub]
res = {"class": type(model).__module__, "dtype": str(next(model.parameters()).dtype),
       "raw": [p["probs"] for p in model.predict(tok, items, calibrated=False)],
       "cal": [p["probs"] for p in model.predict(tok, items, calibrated=True)],
       "fp32": [p["probs"] for p in model.predict(tok, sub, calibrated=False, bf16=False)],
       "reversed": [p["probs"] for p in model.predict(tok, rev, calibrated=False, bf16=False)],
       "example": model.decide(tok, items[0]["state"], [{k: items[0][k] for k in ("type", "instructions", "criteria") if k in items[0]}])}
model.to("cpu")
res["cpu"] = [p["probs"] for p in model.predict(tok, sub[:8], calibrated=False)]
json.dump(res, open(out_path, "w"))
'''

with tempfile.TemporaryDirectory(dir=os.environ.get("CLAUDE_JOB_DIR")) as tmp:
    items_path, out_path = os.path.join(tmp, "items.jsonl"), os.path.join(tmp, "hub.json")
    with open(items_path, "w") as f:
        f.writelines(json.dumps(it) + "\n" for it in items)
    subprocess.run([sys.executable, "-I", "-c", HUB, str(ROOT / a.dir), items_path, json.dumps(subset), out_path],
                   check=True, cwd=tmp)
    with open(out_path) as f:
        hub = json.load(f)


def options(it):
    return ["no", "yes"] if it["type"] == "noul" else it["criteria"]


@torch.no_grad()
def reference(enc, m, its, bf16):
    """This repo's evaluation path: encode() + LIDM forward, probabilities per question."""
    probs = []
    for s in range(0, len(its), 16):
        chunk = its[s:s + 16]
        inputs, _, _, _ = encode(enc, chunk)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            lg = m(*inputs).float()
        probs += [row[: len(options(it))].softmax(-1).tolist() for it, row in zip(chunk, lg)]
    return probs


enc, m, _, _ = load_model(str(ROOT / a.ckpt))
ref = reference(enc, m, items, bf16=True)
temps = calibration.load((ROOT / a.ckpt).parent / "temperatures.json")
ref_cal = [calibration.apply(p, it["type"], temps).tolist() for p, it in zip(ref, items)]
enc.model.float()  # bf16 base weights upcast exactly; the LoRA weights are fp32 already
m.float()
ref32 = reference(enc, m, [items[i] for i in subset], bf16=False)


def diff(p, q):
    return max(float(np.abs(np.array(x) - np.array(y)).max()) for x, y in zip(p, q))


print(f"loaded as {hub['class']} ({hub['dtype']}); cls import blocked in the Hub process")
print("| Set | n | accuracy, original | accuracy, export | same top answer | max abs prob diff (raw / calibrated) |")
print("|---|---|---|---|---|---|")
for name in sets:
    idx = [i for i, it in enumerate(items) if it["set"] == name]
    gold = np.array([items[i]["gold"] for i in idx])
    top_r = np.array([int(np.argmax(ref[i])) for i in idx])
    top_h = np.array([int(np.argmax(hub["raw"][i])) for i in idx])
    print(f"| {name} | {len(idx)} | {(top_r == gold).mean():.3f} | {(top_h == gold).mean():.3f} | {(top_r == top_h).mean():.1%} | "
          f"{diff([ref[i] for i in idx], [hub['raw'][i] for i in idx]):.4f} / "
          f"{diff([ref_cal[i] for i in idx], [hub['cal'][i] for i in idx]):.4f} |")
cal_same = np.mean([int(np.argmax(p)) == int(np.argmax(q)) for p, q in zip(hub["raw"], hub["cal"])])
print(f"\nfp32, export vs original ({len(subset)} questions): max abs prob diff {diff(ref32, hub['fp32']):.2e}")
rev_err = max(float(np.abs(np.array(p) - (np.array(q)[::-1] if items[i]["type"] == "choice" else np.array(q))).max())
              for i, p, q in zip(subset, hub["fp32"], hub["reversed"]))
print(f"options reversed (choice questions): max abs prob diff {rev_err:.2e}")
print(f"CPU fp32 vs GPU fp32 (8 questions): max abs prob diff {diff(hub['cpu'], hub['fp32'][:8]):.2e}")
print(f"temperatures never change the top answer: {cal_same:.1%}")
print("decide() example:", json.dumps(hub["example"])[:300])
