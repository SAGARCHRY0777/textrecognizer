"""One-variable INT8 experiments (24 Dec): which quantized ops cost the gate? -> int8_variants.json

    python results/experiments/scripts/int8_variants.py <out_dir>

Detector: share of FP32 boxes with an INT8 box at IoU >= 0.9 on 30 CORD dev pages; recognizer:
identical greedy reads on 1,000 synthetic + 2,088 CORD dev crops. Recorded before audit 11 #7 moved
calibration off the gate's last 3,000 synthetic rows, so a re-run differs slightly.
"""
import itertools, json, sys, tempfile, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import numpy as np, onnx
from onnxruntime.quantization import QuantFormat, QuantType, quant_pre_process, quantize_static
from ocr_engine.detector import Detector
from ocr_engine.engine import MODEL_DIR, _session_options
from training import cord
from training.data import onnx_reads
from training.metrics import iou
from training.pack import PACKED
from training.quantize import Batches, calibration

OUT = Path(sys.argv[1]); OUT.mkdir(exist_ok=True)

def q(fp32, out, batches, ops, exclude_sub=()):
    with tempfile.TemporaryDirectory() as tmp:
        pre = Path(tmp) / "pre.onnx"
        quant_pre_process(str(fp32), str(pre), skip_symbolic_shape=True)
        names = [n.name for n in onnx.load(str(pre)).graph.node if any(s in n.name for s in exclude_sub)]
        quantize_static(str(pre), str(out), Batches(batches), quant_format=QuantFormat.QDQ,
                        activation_type=QuantType.QInt8, weight_type=QuantType.QInt8, per_channel=True,
                        op_types_to_quantize=ops, nodes_to_exclude=names)
    m, src = onnx.load(str(out)), onnx.load(str(fp32), load_external_data=False)
    del m.metadata_props[:]; m.metadata_props.extend(src.metadata_props); onnx.save(m, str(out))
    return len(names)

t0 = time.time()
det_b, rec_b = calibration(MODEL_DIR)
pages = [rgb for _, rgb, _ in itertools.islice(cord.dev_pages(), 30)]
d32 = Detector(str(MODEL_DIR / "det.onnx"), _session_options(None))
ref = [d32.boxes(d32.prob_map(p))[:, :4] for p in pages]
res = {}
for name, ops, exc in (("det_all", None, ()), ("det_conv_only", ["Conv"], ()),
                       ("det_all_but_head", None, ("prob_head",)), ("det_conv_no_head", ["Conv"], ("prob_head",))):
    path = OUT / f"{name}.onnx"
    n_exc = q(MODEL_DIR / "det.onnx", path, det_b, ops, exc)
    d8 = Detector(str(path), _session_options(None))
    kept = tot = 0; counts = []
    for p, b32 in zip(pages, ref):
        b8 = d8.boxes(d8.prob_map(p))[:, :4]
        kept += sum(any(iou(a, b) >= 0.9 for b in b8) for a in b32); tot += len(b32); counts.append(len(b8))
    res[name] = {"excluded_nodes": n_exc, "iou90": round(kept / tot, 4), "boxes_fp32": tot, "boxes_int8": sum(counts),
                 "mb": round(path.stat().st_size / 2**20, 1)}
    print(name, res[name], f"{time.time()-t0:.0f}s", flush=True)
xs = np.asarray(np.load(PACKED / "synth_x.npy", mmap_mode="r")[-1000:]); xd = np.asarray(np.load(PACKED / "cord_dev_x.npy", mmap_mode="r"))
x = np.concatenate([xs, xd]); a = onnx_reads(x, MODEL_DIR / "rec.onnx")
for name, ops, exc in (("rec_conv_mm", ["Conv", "MatMul", "Gemm"], ()), ("rec_conv_only", ["Conv"], ()),
                       ("rec_no_linear", ["Conv", "MatMul", "Gemm"], ("/linear/",))):
    path = OUT / f"{name}.onnx"
    n_exc = q(MODEL_DIR / "rec.onnx", path, rec_b, ops, exc)
    b = onnx_reads(x, path)
    res[name] = {"excluded_nodes": n_exc, "agree": round(float(np.mean([p == r for p, r in zip(a, b)])), 4), "n": len(a),
                 "mb": round(path.stat().st_size / 2**20, 1)}
    print(name, res[name], f"{time.time()-t0:.0f}s", flush=True)
(OUT / "int8_exp.json").write_text(json.dumps(res, indent=1))
