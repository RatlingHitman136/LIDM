"""Export a LIDM-X UltraBERT checkpoint as a self-contained Hugging Face model folder (custom code, loaded with
`trust_remote_code=True`; no dependency on this repo): the encoder LoRA merged into UltraBERT's weights in fp32 (the
bf16 base weights the model trained on plus the LoRA update), the fusion head, the fitted temperatures, the tokenizer
and the model card (hub/lidmx/README.md). Nothing is uploaded.

    uv run python scripts/export_hub.py --ckpt checkpoints/u-s3a-lidm/last.pt --out dist/lidm-x-ultrabert-380m
"""
import argparse
import json
import shutil
import sys

import torch
from transformers import AutoTokenizer

from cls.model import Encoder
from cls.tracking import ROOT

sys.path.insert(0, str(ROOT))
from hub.lidmx.configuration_lidmx import LidmxConfig
from hub.lidmx.modeling_lidmx import LidmxModel

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="checkpoints/u-s3a-lidm/last.pt")
ap.add_argument("--out", default="dist/lidm-x-ultrabert-380m")
a = ap.parse_args()
ckpt, out = ROOT / a.ckpt, ROOT / a.out

st = torch.load(ckpt, map_location="cpu")
c = st["config"]
supported = {"option_attn": "state", "loops": 1, "prior": "encoder", "option_vector_resolved": "marker", "no_dual_score": False}
assert all(c.get(k) == v for k, v in supported.items()), {k: c.get(k) for k in supported}
enc = Encoder(c["encoder"], device="cpu", lora_rank=c["encoder_lora"], option_attn="state")
assert enc.model.config.model_type == "ultrabert", "the Hub code supports UltraBERT encoders only"
enc.model.float()
enc.load_lora(st["encoder_lora"])
base = enc.model.merge_and_unload()

ec = {k: v for k, v in base.config.to_dict().items()
      if k not in ("auto_map", "architectures", "dtype", "torch_dtype", "transformers_version", "_name_or_path")}
temps_path = ckpt.parent / "temperatures.json"
temps = json.loads(temps_path.read_text()) if temps_path.exists() else {}
config = LidmxConfig(encoder_config=ec, n_blocks=c["n_blocks"], act=enc.act, max_len=c["max_len"],
                     max_opt_len=c["max_opt_len"], temperatures=temps, base_encoder=c["encoder"])
model = LidmxModel(config)
state = {**{f"encoder.{k}": v.float() for k, v in base.state_dict().items()}, **st["model"]}
missing, unexpected = model.load_state_dict(state, strict=False)
assert not missing and not unexpected, (missing[:5], unexpected[:5])
model.float().eval()

LidmxConfig.register_for_auto_class()
LidmxModel.register_for_auto_class("AutoModel")
if out.exists():
    shutil.rmtree(out)
model.save_pretrained(out)
AutoTokenizer.from_pretrained(c["encoder"]).save_pretrained(out)
shutil.copy(ROOT / "hub" / "lidmx" / "README.md", out / "README.md")
# the Hub's standard large-file rules (kept without the dot in hub/lidmx so they do not apply inside this repo)
shutil.copy(ROOT / "hub" / "lidmx" / "gitattributes", out / ".gitattributes")
size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e9
print(f"exported {ckpt.relative_to(ROOT)} -> {out.relative_to(ROOT)}: {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M "
      f"params, {size:.2f} GB, temperatures: {len(temps)} entries; files: {sorted(f.name for f in out.iterdir())}")
