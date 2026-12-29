# Forked from docTR v1.2.0 references/recognition/train.py
# Copyright (C) 2021-2026, Mindee. Licensed under the Apache License 2.0 (see src/ocr_engine/NOTICE).
# Modified for this project; the changes are listed in the docstring below.
"""S2 fine-tuning of a docTR CRNN on IIIT-5K train + replay.

Changes from docTR's reference script:
- data comes from our packed splits (training.pack), never docTR's IIIT5K loader, whose
  validation set is the TEST split; IIIT and replay rows are drawn 1:1 every epoch;
- augmentation runs on the crop content, which is then pasted on the zero canvas, as the engine pads;
- seeds everywhere; bf16 autocast without a GradScaler;
- checkpoint by val CER (CharsetAdapter, training.metrics); early stop on val loss (patience 5);
- no augmentation at validation (the reference inverts 10% of validation images);
- logged per step: loss, grad norm before clipping, lr, img/s and the count of CTC-infeasible
  samples (docTR's loss uses zero_infinity=True, which silently scores them 0); NaN stops the run;
- --sanity: loader checks + overfit 64 samples (the stage-k gate), written to results/loader_check.json;
- BatchNorm keeps the pretrained running statistics (--freeze-bn, default) and IIIT labels get back the
  punctuation the image shows (--restore-punct, default), both after the 24 Dec ablations
  (runs s2_mbv3_s0, s2_mbv3_s0_fbn); each run saves its label changes in restored_labels.json;
- punctuation recall and precision on a replay dev set every epoch (--punct-val);
- DDP, W&B, ClearML, hub push, the LR finder and the synthetic/built-in dataset paths removed.

Run:
  python -m training.train crnn_mobilenet_v3_large --sanity
  python -m training.train crnn_mobilenet_v3_large --replay synth,cord_train --punct-val cord_dev --seed 1 --name s2_mbv3_s1
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
from doctr import transforms as T
from doctr.datasets import VOCABS
from doctr.models import recognition
from doctr.utils import Sample
from rapidfuzz.distance import Levenshtein
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision.transforms.v2 import (
    Compose,
    Normalize,
    RandomGrayscale,
    RandomPerspective,
    RandomPhotometricDistort,
)

from ocr_engine.engine import MODEL_DIR
from ocr_engine.preprocess import normalize
from ocr_engine.recognizer import Recognizer
from training import ledger
from training.data import pretrained_reads
from training.metrics import METRICS, per_sample, punct_precision, punct_recall
from training.pack import PACKED, SIZE, check_packed

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"


def augmentations() -> Compose:
    """docTR's reference training augmentations, unchanged. None flips or rotates by 180 degrees."""
    return Compose(
        [
            T.RandomApply(T.ColorInversion(), 0.1),
            T.ImageTorchvisionTransform(RandomGrayscale(p=0.1)),
            T.ImageTorchvisionTransform(RandomPhotometricDistort(p=0.1)),
            T.RandomApply(T.RandomShadow(), p=0.4),
            T.RandomApply(T.GaussianNoise(mean=0, std=0.1), 0.1),
            T.RandomApply(T.GaussianBlur(sigma=(0.5, 1.5)), 0.3),
            T.ImageTorchvisionTransform(RandomPerspective(distortion_scale=0.2, p=0.3)),
        ]
    )


class Packed(Dataset):
    """Rows of one or more packed sets, in order. Memmaps open lazily inside each worker."""

    def __init__(self, names: list[str], augment=None, limit: int | None = None):
        self.names, self.augment, self._x = list(names), augment, None
        self.y, self.hw, self.index = [], [], []
        for k, n in enumerate(self.names):
            meta = check_packed(n)  # images, labels and meta from the same packing run
            self.y.append(np.load(PACKED / f"{n}_y.npy"))
            self.hw.append(list(zip(meta["content_h"], meta["content_w"], strict=True)))
            self.index += [(k, i) for i in range(meta["n"])]
        self.index = self.index[:limit]

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, str]:
        if self._x is None:
            self._x = [np.load(PACKED / f"{n}_x.npy", mmap_mode="r") for n in self.names]
        k, i = self.index[idx]
        h, w = self.hw[k][i]
        img = torch.from_numpy(np.array(self._x[k][i, :h, :w])).permute(2, 0, 1).float() / 255
        if self.augment is not None:
            img = self.augment(Sample(image=img)).image.clamp(0, 1)  # docTR transforms take Samples
        if img.shape[1] > SIZE[0] or img.shape[2] > SIZE[1]:
            raise ValueError(f"augmentation grew the crop to {tuple(img.shape)}")
        # paste on the zero canvas, top-left, no resize: exactly the engine's recognizer input
        return F.pad(img, (0, SIZE[1] - img.shape[2], 0, SIZE[0] - img.shape[1])), str(self.y[k][i])


class Mix(Sampler):
    """Every epoch: each of the first n_iiit rows once, plus as many replay rows (1:1), shuffled.
    n_iiit = 0 (--no-iiit): `draws` replay rows an epoch, the size of an IIIT epoch."""

    def __init__(self, n_iiit: int, n_replay: int, seed: int, draws: int = 0):
        self.n_iiit, self.n_replay, self.seed, self.epoch = n_iiit, n_replay, seed, 0
        self.n_rep = n_iiit or draws  # replay rows per epoch

    def __len__(self) -> int:
        return self.n_iiit + (self.n_rep if self.n_replay else 0)

    def __iter__(self):
        rng = np.random.default_rng([self.seed, self.epoch])
        self.epoch += 1
        idx = rng.permutation(self.n_iiit)
        if self.n_replay:
            rep = rng.choice(self.n_replay, self.n_rep, replace=self.n_replay < self.n_rep)
            idx = np.concatenate([idx, self.n_iiit + rep])
        return iter(rng.permutation(idx).tolist())


def train_mode(model, freeze_bn: bool) -> None:
    """model.train(); with freeze_bn, BatchNorm keeps the pretrained running statistics (its scale
    and shift still learn). Fine-tuning on ~3k mixed, augmented crops moved them (mean |drift| 2.1):
    putting the pretrained stats back into s2_mbv3_s0 gave IIIT val CER 3.37% -> 2.97%, one run and
    inside the paired 95% CI (results/experiments/bn_drift.json); frozen BN is the standard practice
    for fine-tuning on a small set, and run s2_mbv3_s0_fbn kept the direction."""
    model.train()
    if freeze_bn:
        for m in model.modules():
            if isinstance(m, torch.nn.BatchNorm1d | torch.nn.BatchNorm2d):
                m.eval()


def seed_everything(seed: int) -> torch.Generator:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False  # seeded, not bit-reproducible on GPU (LSTM kernels)
    return torch.Generator().manual_seed(seed)


def _worker_init(_):
    s = torch.initial_seed() % 2**32  # distinct per worker, derived from the loader's generator
    random.seed(s)
    np.random.seed(s)


def loader(ds: Dataset, batch: int, workers: int, gen=None, sampler=None) -> DataLoader:
    return DataLoader(
        ds,
        batch_size=batch,
        sampler=sampler,
        shuffle=False,
        num_workers=workers,
        persistent_workers=workers > 0,
        worker_init_fn=_worker_init,
        generator=gen,
        pin_memory=True,
        drop_last=sampler is not None,
    )


def infeasible(model, logits: torch.Tensor, targets: list[str]) -> int:
    """Samples whose CTC loss is infinite: their target cannot fit in the time steps."""
    gt, seq_len = model.build_target(targets)
    logp = F.log_softmax(logits.float(), -1).permute(1, 0, 2)
    per = F.ctc_loss(
        logp,
        torch.from_numpy(gt),
        torch.full((len(targets),), logp.shape[0], dtype=torch.int32),
        torch.tensor(seq_len, dtype=torch.int32),
        len(model.vocab),
        reduction="none",
        zero_infinity=False,
    )
    return int((~torch.isfinite(per)).sum())


def with_punct(read: str, label: str) -> str:
    """IIIT labels drop punctuation the image shows ('life' for 'life.', '1025' for '$10.25'):
    keep the read when its letters and digits (any script, case kept) are exactly the label."""
    return read if "".join(c for c in read if c.isalnum()) == label else label


def restored_labels(name: str) -> np.ndarray:
    """Labels of a packed IIIT set plus the punctuation the image shows, read by the pinned
    pretrained recognizer: one relabelling for every architecture (relabelling with the
    model being trained gave vgg16 other labels than mobilenet). 154/1600 train, 37/400 val change;
    eyeballed in results/eda/private/relabel_probe.png. Training on the bare labels taught the model
    to drop visible punctuation, and val loss rewarded it (run s2_mbv3_s0)."""
    x = np.load(PACKED / f"{name}_x.npy", mmap_mode="r")
    y = np.load(PACKED / f"{name}_y.npy")
    return np.array([with_punct(r, str(t)) for r, t in zip(pretrained_reads(x), y, strict=True)])


def validate(model, val_dl, punct_dl, device, norm) -> dict:
    """IIIT val metrics + top confusions; punctuation recall and precision on --punct-val if given."""
    res, vp, vg = evaluate(model, val_dl, device, norm)
    res["confusions"] = confusions(vp, vg)
    if punct_dl is not None:
        r, preds, gts = evaluate(model, punct_dl, device, norm)
        res["punct_recall"], res["punct_cer"] = punct_recall(preds, gts), r["cer"]
        res["punct_precision"] = punct_precision(preds, gts)
    return res


@torch.no_grad()
def evaluate(model, dl: DataLoader, device, norm) -> tuple[dict, list[str], list[str]]:
    model.eval()
    preds, gts, loss_sum = [], [], 0.0
    for x, y in dl:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(norm(x.to(device, non_blocking=True)), list(y), return_preds=True)
        loss_sum += out["loss"].item() * len(y)
        preds += [p for p, _ in out["preds"]]
        gts += list(y)
    ci, cs = per_sample(preds, gts), per_sample(preds, gts, cs=True)
    res = {
        "val_loss": loss_sum / len(gts),
        "cer": float(METRICS["cer"](ci)),
        "acc_ci": float(METRICS["acc"](ci)),
        "acc_cs": float(METRICS["acc"](cs)),
    }
    return res, preds, gts


def confusions(preds: list[str], gts: list[str], k: int = 20) -> list[tuple[str, int]]:
    """Top-k character substitutions truth>pred on val."""
    c = {}
    for p, g in zip(preds, gts, strict=True):
        for op in Levenshtein.editops(g, p):
            if op.tag == "replace":
                key = f"{g[op.src_pos]}>{p[op.dest_pos]}"
                c[key] = c.get(key, 0) + 1
    return sorted(c.items(), key=lambda kv: -kv[1])[:k]


def sanity(args, model, device, norm, gen) -> int:
    """Stage-k gate: batch format, CTC feasibility, 1:1 mix, overfit 64, deterministic validation."""
    report, ok = {}, True
    names = ["iiit_train", *args.replay]
    ds = Packed(names, augmentations())
    n_iiit = len(Packed(["iiit_train"]))
    dl = loader(ds, 64, args.workers, gen, Mix(n_iiit, len(ds) - n_iiit, args.seed))
    drawn = [ds.index[i][0] != 0 for i in dl.sampler]  # set 0 is iiit_train
    report["replay_share"] = float(np.mean(drawn)) if args.replay else None
    x, y = next(iter(dl))
    xn = norm(x)
    lo, hi = norm(torch.zeros(1, 3, 1, 1)), norm(torch.ones(1, 3, 1, 1))  # normalised 0 and 1
    report["batch"] = {"shape": list(xn.shape), "dtype": str(xn.dtype), "mean": float(xn.mean())}
    # The mean is not a useful gate: the zero pad normalises to -2.3 and fills 25-50% of an IIIT
    # row (the engine sees the same). Range proves /255 + normalisation happened exactly once.
    report["batch"]["in_range"] = bool(((xn >= lo - 1e-5) & (xn <= hi + 1e-5)).all())
    ok &= list(xn.shape) == [64, 3, *SIZE] and xn.dtype == torch.float32
    ok &= report["batch"]["in_range"]
    ok &= report["replay_share"] is None or abs(report["replay_share"] - 0.5) <= 0.05
    train_mode(model, args.freeze_bn)
    with (
        torch.no_grad(),
        torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"),
    ):
        out = model(norm(x.to(device)), list(y), return_model_output=True)
    report["infeasible_first_batch"] = infeasible(model, out["out_map"], list(y))
    ok &= report["infeasible_first_batch"] == 0

    fixed = Packed(["iiit_train"], limit=64)  # no augmentation
    xb, yb = next(iter(loader(fixed, 64, 0)))
    # without augmentation the loader must hand the model exactly the engine's input
    rows = np.load(PACKED / "iiit_train_x.npy", mmap_mode="r")[:64]
    eng = Recognizer(
        str(MODEL_DIR / "rec.onnx"), ort.SessionOptions()
    )  # the engine's own constants
    engine_x = torch.from_numpy(normalize(np.asarray(rows), eng.mean, eng.std))
    report["equals_engine_input"] = bool(torch.allclose(norm(xb), engine_x, atol=1e-5))
    ok &= report["equals_engine_input"]
    xb = norm(xb.to(device))
    opt = torch.optim.AdamW(model.parameters(), 1e-3, eps=1e-6, weight_decay=1e-4)
    for _ in range(args.sanity_steps):
        train_mode(model, args.freeze_bn)
        opt.zero_grad()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss = model(xb, list(yb))["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
        opt.step()
    model.eval()
    with (
        torch.no_grad(),
        torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"),
    ):
        preds = [p for p, _ in model(xb)["preds"]]
    report["overfit64_exact"] = float(np.mean([p == t for p, t in zip(preds, yb, strict=True)]))
    report["overfit64_final_loss"] = loss.item()
    ok &= report["overfit64_exact"] >= 0.95
    val = loader(Packed(["iiit_val"]), args.batch, 0)
    a, b = evaluate(model, val, device, norm)[0], evaluate(model, val, device, norm)[0]
    report["val_twice_identical"] = a == b
    ok &= a == b
    report["pass"] = bool(ok)
    out_path = ROOT / "results" / "loader_check.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    ledger.sync()
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("arch", choices=["crnn_mobilenet_v3_large", "crnn_vgg16_bn"])
    ap.add_argument("--replay", type=lambda s: [p for p in s.split(",") if p], default=[])
    ap.add_argument("--punct-val", help="packed set scored for punctuation recall each epoch")
    ap.add_argument("--name", help="run folder under runs/ (default: arch_seed_time)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4, help="docTR's 1e-3 divided by 10")
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=5)
    # the S2 recipe since the 24 Dec ablations (s2_mbv3_s0 = neither, s2_mbv3_s0_fbn = BN only)
    on = {"action": argparse.BooleanOptionalAction, "default": True}
    ap.add_argument("--freeze-bn", **on, help="keep pretrained BatchNorm statistics")
    ap.add_argument("--restore-punct", **on, help="IIIT labels + the punctuation the image shows")
    ap.add_argument(
        "--no-iiit",
        action="store_true",
        help="train on --replay only (licence-clean); IIIT val still picks",
    )
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--sanity", action="store_true", help="loader checks + overfit 64, then exit")
    ap.add_argument("--sanity-steps", type=int, default=300)
    args = ap.parse_args(argv)
    if args.no_iiit and (not args.replay or args.sanity):
        ap.error("--no-iiit needs --replay, and --sanity checks the IIIT mix only")

    gen = seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = recognition.__dict__[args.arch](pretrained=True, vocab=VOCABS["french"]).to(device)
    norm = Normalize(model.cfg["mean"], model.cfg["std"])
    if args.sanity:
        return sanity(args, model, device, norm, gen)

    name = args.name or f"{args.arch}_s{args.seed}_{time.strftime('%Y%m%d-%H%M%S')}"
    run = RUNS / name
    run.mkdir(parents=True, exist_ok=False)
    ds = Packed([*([] if args.no_iiit else ["iiit_train"]), *args.replay], augmentations())
    val_ds, restored, changes = Packed(["iiit_val"]), {}, {}
    if args.restore_punct:  # set 0 is IIIT in both; val too, else val loss rewards dropping it
        sets = (
            [("iiit_val", val_ds)] if args.no_iiit else [("iiit_train", ds), ("iiit_val", val_ds)]
        )
        for k, d in sets:
            new = restored_labels(k)
            changes[k] = {
                int(i): [str(d.y[0][i]), str(new[i])] for i in np.flatnonzero(new != d.y[0])
            }
            restored[k] = len(changes[k])
            d.y[0] = new
        (run / "restored_labels.json").write_text(json.dumps(changes, indent=1, ensure_ascii=False))
    n_iiit = len(Packed(["iiit_train"]))
    mix = (
        Mix(0, len(ds), args.seed, 2 * n_iiit)
        if args.no_iiit
        else Mix(n_iiit, len(ds) - n_iiit, args.seed)
    )
    train_dl = loader(ds, args.batch, args.workers, gen, mix)
    val_dl = loader(val_ds, args.batch, 0)
    punct_dl = loader(Packed([args.punct_val]), args.batch, 0) if args.punct_val else None
    data_meta = {
        n: json.loads((PACKED / f"{n}_meta.json").read_text())["n"]
        for n in [*([] if args.no_iiit else ["iiit_train"]), "iiit_val", *args.replay]
        + list(filter(None, [args.punct_val]))
    }
    (run / "meta.json").write_text(
        json.dumps(
            {
                "args": vars(args),
                "rows": data_meta,
                "restored_punct": restored,
                "torch": torch.__version__,
                "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            },
            indent=2,
        )
    )

    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], args.lr, eps=1e-6, weight_decay=args.wd
    )
    sched = CosineAnnealingLR(opt, args.epochs * len(train_dl), eta_min=args.lr / 25e4)
    log = open(run / "log.jsonl", "a", encoding="utf-8")  # noqa: SIM115 (open for the whole run)
    # the untouched pretrained model through the same evaluation: what the forgetting gate compares to
    log.write(json.dumps({"baseline": validate(model, val_dl, punct_dl, device, norm)}) + "\n")
    saved, best_loss, stale, step, norms = (float("inf"),) * 2, float("inf"), 0, 0, []
    for epoch in range(args.epochs):
        train_mode(model, args.freeze_bn)
        t0 = time.perf_counter()
        for x, y in train_dl:
            opt.zero_grad()
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(
                    norm(x.to(device, non_blocking=True)), list(y), return_model_output=True
                )
            loss = out["loss"]
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at step {step}")
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 5))
            opt.step()
            lr = sched.get_last_lr()[0]  # the rate this step used
            sched.step()
            with torch.no_grad():
                bad = infeasible(model, out["out_map"], list(y))
            spike = len(norms) >= 20 and gn > 10 * statistics.median(norms[-100:])
            norms.append(gn)
            rec = {"step": step, "epoch": epoch, "loss": loss.item(), "grad_norm": gn}
            rec |= {"lr": lr, "infeasible": bad, "grad_spike": spike}
            rec["img_s"] = len(y) / (time.perf_counter() - t0)  # includes waiting for the loader
            t0 = time.perf_counter()
            log.write(json.dumps(rec) + "\n")
            step += 1
        res = validate(model, val_dl, punct_dl, device, norm)
        improved = (res["cer"], res["val_loss"]) < saved  # lower CER; a tie goes to lower loss
        if improved:
            saved = (res["cer"], res["val_loss"])
            torch.save(model.state_dict(), run / "best.pt")
        stale = 0 if res["val_loss"] < best_loss else stale + 1
        best_loss = min(best_loss, res["val_loss"])
        log.write(json.dumps({"epoch": epoch, **res, "saved": improved}) + "\n")
        log.flush()
        print(f"epoch {epoch}: {res} {'(saved)' if improved else ''}", flush=True)
        if stale >= args.patience:
            print(f"early stop: val loss has not improved for {args.patience} epochs")
            break
    log.close()
    ledger.sync()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
