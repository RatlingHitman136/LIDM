"""Laya's architecture (joint encoder + its 2-layer head) on a bare encoder, before any Laya training: the start of
the same-backbone joint baseline. Config as the released Laya checkpoint, with the encoder swapped; fresh head.

    uv run python scripts/make_laya_base.py --encoder dmis-lab/UltraBERT-380M --out checkpoints/laya-ultra-base
"""
import argparse
import json
import os

from laya.common import build_model
from laya.train import load_checkpoint, resolve_checkpoint_dir, save_checkpoint
from transformers import AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--encoder", default="dmis-lab/UltraBERT-380M")
ap.add_argument("--out", default="checkpoints/laya-ultra-base")
a = ap.parse_args()

with open(os.path.join(resolve_checkpoint_dir("convaiinnovations/laya"), "rl_agent_config.json")) as f:
    cfg = {k: v for k, v in json.load(f).items() if k not in ("temperature", "temperature_by_options", "training")}
cfg["encoder"] = a.encoder
model = build_model(cfg)
tok = AutoTokenizer.from_pretrained(a.encoder)
if tok.cls_token is None:  # Laya opens every sequence with cls; UltraBERT's own start token is its bos
    tok.cls_token = tok.bos_token
assert None not in (tok.cls_token_id, tok.sep_token_id, tok.mask_token_id), "Laya needs cls, sep and mask tokens"
save_checkpoint(model, tok, cfg, a.out)
m2, tok2, _ = load_checkpoint(a.out)  # round trip: what laya_finetune will load
assert tok2.cls_token_id == tok.cls_token_id and m2.encoder.config.model_type == model.encoder.config.model_type
print("saved", a.out, model.encoder.config.model_type, sum(p.numel() for p in model.parameters()) // 10**6, "M params")
