"""Why did fine-tuning raise IIIT val CER? Put the pretrained BatchNorm statistics back into a run's
best.pt and score all three on the same val crops (24 Dec, run s2_mbv3_s0 = the plan's recipe).

    python results/experiments/scripts/bn_drift.py s2_mbv3_s0   -> results/experiments/bn_drift.json
"""

import json
import sys

import torch
from doctr.datasets import VOCABS
from doctr.models import recognition
from torchvision.transforms.v2 import Normalize

from training.data import ROOT
from training.metrics import METRICS, paired_diff, per_sample
from training.train import Packed, loader

run = sys.argv[1]
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
val = loader(Packed(["iiit_val"]), 64, 0)
ckpt = torch.load(ROOT / "runs" / run / "best.pt", map_location=dev)


def build(state=None):
    m = recognition.crnn_mobilenet_v3_large(pretrained=True, vocab=VOCABS["french"]).to(dev)
    if state is not None:
        m.load_state_dict(state)
    return m.eval()


@torch.no_grad()
def score(m):
    norm, preds, gts = Normalize(m.cfg["mean"], m.cfg["std"]), [], []
    for x, y in val:  # same autocast as train.py's validation
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            preds += [p for p, _ in m(norm(x.to(dev)))["preds"]]
        gts += list(y)
    return per_sample(preds, gts)


pre = build()
bn = [k for k in ckpt if k.endswith(("running_mean", "running_var"))]
mixed = dict(ckpt) | {k: pre.state_dict()[k] for k in bn}
ps = {
    "pretrained": score(pre),
    "finetuned": score(build(ckpt)),
    "finetuned_pretrained_bn": score(build(mixed)),
}
out = {
    "run": run,
    "bn_tensors": len(bn),
    "bn_mean_abs_drift": float(
        torch.stack([(ckpt[k] - pre.state_dict()[k]).abs().mean() for k in bn]).mean()
    ),
    **{f"{k}_cer": float(METRICS["cer"](v)) for k, v in ps.items()},
    **{f"{k}_acc_ci": float(METRICS["acc"](v)) for k, v in ps.items()},
    **{
        f"{k}_minus_pretrained_cer": paired_diff(ps[k], ps["pretrained"], "cer")
        for k in ("finetuned", "finetuned_pretrained_bn")
    },
}
(ROOT / "results" / "experiments" / "bn_drift.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
