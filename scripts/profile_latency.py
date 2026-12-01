"""Step 2: where LIDM-X's per-case latency goes (typed-decisions cases, 5 questions over one state, batch = one case):
tokenisation + both encoder passes (encode_x) and the fusion head; then the same with the encoder LoRA merged into the
base weights (no extra LoRA matmuls), checking that predictions agree.

    uv run python scripts/profile_latency.py --ckpt checkpoints/s2xcs-lidm/best.pt [--cases 120]
"""
import argparse
import collections
import time

import numpy as np
import torch

from cls.tracking import ROOT
from cls.train import encode, load_model, read_jsonl

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="checkpoints/s2xcs-lidm/best.pt")
ap.add_argument("--cases", type=int, default=120)
a = ap.parse_args()

by_case = collections.defaultdict(list)
for it in read_jsonl(ROOT / "data" / "td" / "test.jsonl"):
    by_case[it["case"]].append(it)
cases = list(by_case.values())[: a.cases]
enc, m, prior, _ = load_model(a.ckpt)


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


@torch.no_grad()
def run(warmup=10):
    t_enc, t_head, preds = [], [], []
    for i, items in enumerate(cases):
        t0 = sync()
        inputs, _, _, cos = encode(enc, items, prior)
        t1 = sync()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = m(*inputs, prior=cos).float()
        t2 = sync()
        if i >= warmup:
            t_enc.append((t1 - t0) * 1000)
            t_head.append((t2 - t1) * 1000)
        preds.append(logits.argmax(-1).tolist())
    return np.median(t_enc), np.median(t_head), preds


e, h, p0 = run()
print(f"as trained (LoRA adapters): encoder passes {e:.1f} ms + head {h:.1f} ms = {e + h:.1f} ms per case (median)")
enc.model = enc.model.merge_and_unload()
enc.lora_rank = 0
e2, h2, p1 = run()
agree = np.mean([x == y for px, py in zip(p0, p1) for x, y in zip(px, py)])
print(f"LoRA merged:                encoder passes {e2:.1f} ms + head {h2:.1f} ms = {e2 + h2:.1f} ms per case; "
      f"same top answer for {agree:.1%} of questions")
