"""Step 1: an external retrieval prior on top of LIDM-X at inference. For choice questions, score = LIDM-X logit +
w x cos(query, option) from a retrieval model; w is fitted on half of the 40 held-out label sets (split by source) and
applied unchanged everywhere else. Reports LIDM-X alone, the retrieval model alone and the blend per set.

    uv run python scripts/eval_retrieval_prior.py --ckpt checkpoints/s2x-lidm/last.pt
"""
import argparse
import json
import random

import numpy as np
import torch
import torch.nn.functional as F

from cls.data import context_suite as cs
from cls.tracking import ROOT
from cls.train import encode, load_model, read_jsonl

RETRIEVERS = {  # name -> (model, query prompt (gets the question), option prefix)
    "bge": ("BAAI/bge-base-en-v1.5", None, ""),
    "ultra": ("dmis-lab/UltraBERT-Embed-150M", "Instruct: {q}\nQuery: ", "Label: "),
}
W_GRID = [0, 1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64]

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="checkpoints/s2x-lidm/last.pt")
ap.add_argument("--n", type=int, default=1000)
a = ap.parse_args()

rng = random.Random(0)
lab = {s: read_jsonl(ROOT / "data" / "stage2" / f"{s}.jsonl") for s in
       ("eval_heldout_sources", "eval_banking77_names", "eval_banking77_desc", "eval_clinc150")}
sources = sorted({it["task"] for it in lab["eval_heldout_sources"]})
fit_src = set(rng.sample(sources, len(sources) // 2))
sets = {"heldout (fit half)": [it for it in lab["eval_heldout_sources"] if it["task"] in fit_src],
        "heldout (other half)": [it for it in lab["eval_heldout_sources"] if it["task"] not in fit_src],
        "banking77 names": lab["eval_banking77_names"], "banking77 descriptions": lab["eval_banking77_desc"],
        "clinc150": lab["eval_clinc150"]}
suite = cs.load_suite(n=a.n, tasks=["race", "quail", "vitaminc", "anli", "condaqa", "when2call", "wanli"])
sets.update({t: v for t, v in suite.items()})
sets["typed decisions (choice)"] = [it for it in read_jsonl(ROOT / "data" / "td" / "test.jsonl") if it["type"] == "choice"]
sets = {k: [it for it in v if it["type"] == "choice"] for k, v in sets.items()}

@torch.no_grad()
def lidm_logits(ckpt, sets):
    """LIDM-X logits (as trained, with its in-model prior) for every set; the model is freed on return."""
    enc, m, prior, _ = load_model(ckpt)
    res = {}
    for k, items in sets.items():
        out = []
        for i in range(0, len(items), 16):
            chunk = items[i:i + 16]
            inputs, _, _, cos = encode(enc, chunk, prior)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = m(*inputs, prior=cos).float()
            out += [row[: len(it["criteria"])].cpu().numpy() for it, row in zip(chunk, lg)]
        res[k] = out
    return res


logits = lidm_logits(a.ckpt, sets)
torch.cuda.empty_cache()


class Retriever:
    """CLS pooling, L2-normalised (both retrievers pool on the first token); option embeddings cached."""

    def __init__(self, name, q_prompt, opt_prefix):
        from transformers import AutoModel, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name, dtype=torch.bfloat16).cuda().eval()
        self.q_prompt, self.opt_prefix, self.cache = q_prompt, opt_prefix, {}

    @torch.no_grad()
    def embed(self, texts):
        out = []
        for i in range(0, len(texts), 64):
            b = self.tok(texts[i:i + 64], padding=True, truncation=True, max_length=512, return_tensors="pt").to("cuda")
            out.append(F.normalize(self.model(**b).last_hidden_state[:, 0].float(), dim=-1).cpu())
        return torch.cat(out).numpy()

    def cosines(self, items):
        queries = [(self.q_prompt.format(q=it["instructions"]) if self.q_prompt else "") + it["state"] for it in items]
        miss = sorted({o for it in items for o in it["criteria"]} - set(self.cache))
        for o, v in zip(miss, self.embed([self.opt_prefix + o for o in miss]) if miss else []):
            self.cache[o] = v
        qv = self.embed(queries)
        return [np.stack([self.cache[o] for o in it["criteria"]]) @ q for it, q in zip(items, qv)]


def acc(scores, items):
    return float(np.mean([int(np.argmax(s)) == it["gold"] for s, it in zip(scores, items)]))


results = {}
for rname, (model, qp, op) in RETRIEVERS.items():
    r = Retriever(model, qp, op)
    cos = {k: r.cosines(v) for k, v in sets.items()}
    fit = "heldout (fit half)"
    w = max(W_GRID, key=lambda w: acc([lg + w * c for lg, c in zip(logits[fit], cos[fit])], sets[fit]))
    results[rname] = {"w": w}
    for k, items in sets.items():
        row = {"n": len(items), "lidm": acc(logits[k], items), "retriever": acc(cos[k], items),
               "blend": acc([lg + w * c for lg, c in zip(logits[k], cos[k])], items)}
        results[rname][k] = row
        print(json.dumps({"retriever": rname, "w": w, "set": k, **{x: round(y, 4) if isinstance(y, float) else y for x, y in row.items()}}), flush=True)
    del r
    torch.cuda.empty_cache()
(ROOT / "artifacts" / "retrieval_prior.json").write_text(json.dumps(results, indent=2))
