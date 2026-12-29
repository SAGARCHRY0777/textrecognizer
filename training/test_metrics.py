"""Hand-computed checks for training/metrics.py.  Run: python -m pytest training/test_metrics.py"""

import json
from pathlib import Path

import numpy as np
import pytest

from training.metrics import METRICS, adapt, ece, mcnemar, paired_diff, pct, per_sample, score

ROOT = Path(__file__).resolve().parents[1]


def test_adapter_filters_both_sides():
    assert adapt("Hello, World!", cs=False) == "helloworld"
    assert adapt("Hello, World!", cs=True) == "HelloWorld"
    assert adapt("€12.50", cs=False) == "1250"
    # punctuation in the prediction is not an error once both sides are adapted
    assert per_sample(["www.Top.com"], ["WWWTOPCOM"])["exact"].tolist() == [1]
    assert per_sample(["www.Top.com"], ["WWWTOPCOM"], cs=True)["exact"].tolist() == [0]


def test_pct_rounds_half_up_the_same_way_everywhere():
    # 0.6685 is the shipped model's T3 accuracy: round() would print 66.8, the docs print 66.9
    assert [pct(x) for x in (0.6685, 0.8237, 0.0, 1.0)] == ["66.9", "82.4", "0.0", "100.0"]
    assert pct(np.float64(0.6685)) == "66.9" and pct(0.12345, 2) == "12.35" and pct(0.5, 0) == "50"


@pytest.mark.parametrize(
    ("pred", "gt", "dist", "match"),
    [
        ("abd", "abc", 1, 2),
        ("ab", "abc", 1, 2),
        ("abc", "ab", 1, 2),
        ("", "abc", 3, 0),
        ("abc", "abc", 0, 3),
    ],
)
def test_per_sample_counts(pred, gt, dist, match):
    ps = per_sample([pred], [gt])
    assert (ps["dist"][0], ps["match"][0], ps["n_gt"][0], ps["n_pred"][0]) == (
        dist,
        match,
        len(gt),
        len(pred),
    )


def test_corpus_metrics_by_hand():
    ps = per_sample(["abd", "ab"], ["abc", "ab"])  # dist 1+0, match 2+2, |gt| 3+2, |pred| 3+2
    m = {k: float(f(ps)) for k, f in METRICS.items()}
    assert m["acc"] == 0.5
    assert m["cer"] == pytest.approx(1 / 5)
    assert [m["char_p"], m["char_r"], m["char_f1"]] == pytest.approx([4 / 5] * 3)
    assert m["ned1"] == pytest.approx(((1 - 1 / 3) + 1) / 2)
    assert m["mean_lev"] == 0.5
    # precision and recall separate when lengths differ
    ps = per_sample(["ab"], ["abc"])
    assert float(METRICS["char_p"](ps)) == 1.0 and float(METRICS["char_r"](ps)) == pytest.approx(
        2 / 3
    )


def test_bootstrap_ci_brackets_value_and_is_deterministic():
    rng = np.random.default_rng(1)
    gts = ["word"] * 300
    preds = ["word" if x else "ward" for x in rng.random(300) < 0.8]
    ps = per_sample(preds, gts)
    a, b = score(ps, n_boot=2000), score(ps, n_boot=2000)
    assert a == b
    for v, lo, hi in a.values():
        assert lo <= v <= hi
    v, lo, hi = a["acc"]
    assert 0.03 < hi - lo < 0.12  # about ±2.3 pt at n=300, p=0.8


def test_paired_diff_and_mcnemar():
    ps = per_sample(["a", "b", "c"], ["a", "b", "x"])
    assert paired_diff(ps, ps, "cer", n_boot=500) == (0.0, 0.0, 0.0)
    a = np.array([1] * 10 + [0] * 5, bool)
    b = np.array([0] * 10 + [0] * 5, bool)
    r = mcnemar(a, b)
    assert (r["a_only"], r["b_only"]) == (10, 0) and r["p"] == pytest.approx(2 * 0.5**10)
    assert mcnemar(a, a)["p"] == 1.0
    with pytest.raises(ValueError):
        per_sample(["a"], ["a", "b"])


def test_ece():
    assert ece(np.array([1.0, 1.0]), np.array([1, 1])) == 0.0
    assert ece(np.array([0.9] * 10), np.array([1] * 5 + [0] * 5)) == pytest.approx(0.4)


def test_punct_recall_counts_aligned_punctuation_only():
    from training.metrics import punct_recall

    # "1,250.00": both kept; "$5": "$" dropped; "a-b": "-" read as "." (substitution = miss)
    assert punct_recall(["1,250.00", "5", "a.b"], ["1,250.00", "$5", "a-b"]) == 2 / 4
    assert np.isnan(punct_recall(["abc"], ["abc"]))


def test_punct_precision_catches_added_punctuation():
    from training.metrics import punct_precision, punct_recall

    preds, gts = ["$5.00.", "a-b", "x!"], ["$5.00", "a-b", "x"]  # "." after 5.00 and "!" invented
    assert punct_recall(preds, gts) == 1.0
    assert punct_precision(preds, gts) == 3 / 5


def test_ship_rule_decides_as_declared():
    """Rule 1 then rule 2 on synthetic reads of 400 words: a 1-word gain ships nothing; a 30-word gain
    ships the best seed; vgg16 wins only by beating the mobilenet seed mean beyond its range AND being
    eligible itself; a run that loses >2 pt of punctuation recall never ships."""
    from training.metrics import per_sample
    from training.ship_rule import MOBILENET, VGG, cer, decide

    gts = [f"word{i:03d}" for i in range(400)]

    def run(spec):
        res, ps = {}, {}
        for name, (arch, trained, wrong, *punct) in spec.items():
            preds = [g[:-1] + "x" if i in set(wrong) else g for i, g in enumerate(gts)]
            ps[name] = per_sample(preds, gts)
            res[name] = {"arch": arch, "trained": trained, "val_cer": cer(ps[name]),
                         "cord_dev_punct_recall": punct[0] if punct else 0.93}  # fmt: skip
        return decide(res, ps)

    base = {f"pretrained_{MOBILENET}": (MOBILENET, False, range(40))}
    tiny = {f"mb_s{s}": (MOBILENET, True, range(1 + s, 40)) for s in range(3)}  # 1-3 words fixed
    arch, ship, _, decision = run(base | tiny)
    assert (arch, ship) == (MOBILENET, f"pretrained_{MOBILENET}") and decision.startswith("fail")

    big = {f"mb_s{s}": (MOBILENET, True, range(30 + s, 40)) for s in range(3)}  # 30-32 words fixed
    arch, ship, rule4, decision = run(base | big)
    assert (arch, ship, rule4) == (MOBILENET, "mb_s2", None) and decision.startswith("pass")

    vgg = {f"pretrained_{VGG}": (VGG, False, range(20)), "vgg_s0": (VGG, True, [])}
    arch, ship, rule4, _ = run(base | big | vgg)
    assert (arch, ship) == (VGG, "vgg_s0") and rule4["vgg16_wins"]

    # vgg16 wins rule 2 but does not beat its own pretrained model: the eligible mobilenet ships
    flat = {f"pretrained_{VGG}": (VGG, False, []), "vgg_s0": (VGG, True, [])}
    arch, ship, rule4, decision = run(base | big | flat)
    assert (
        (arch, ship) == (MOBILENET, "mb_s2") and rule4["vgg16_wins"] and decision.startswith("pass")
    )

    # today's path: rule 2 favours vgg16, nothing is eligible -> the pinned pretrained mobilenet
    arch, ship, rule4, decision = run(base | tiny | flat)
    assert (arch, ship) == (MOBILENET, f"pretrained_{MOBILENET}") and rule4["vgg16_wins"]
    assert decision.startswith("fail")

    # only vgg16 runs, one eligible: rule 2 needs mobilenet seeds, so the pretrained mobilenet ships
    # (main() always scores it) and the decision names the run that passed rule 1
    vgg_only = {f"pretrained_{VGG}": (VGG, False, range(20)), "vgg_s0": (VGG, True, [])}
    arch, ship, rule4, decision = run(base | vgg_only)
    assert (arch, ship, rule4) == (MOBILENET, f"pretrained_{MOBILENET}", None)
    assert decision.startswith("fail") and "vgg_s0 passed rule 1" in decision

    # punctuation gate: mb_s2 is the best CER but drops 3 pt of punctuation recall -> mb_s1 ships
    lossy = big | {"mb_s2": (MOBILENET, True, range(32, 40), 0.90)}
    assert run(base | lossy)[1] == "mb_s1"
    assert run(base | {n: (*v[:3], 0.90) for n, v in big.items()})[3].startswith("fail")


def test_word_matches_are_one_to_one_by_iou_and_exact_text():
    from training.metrics import iou, word_f1, word_matches

    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == 50 / 150 and iou((0, 0, 1, 1), (2, 2, 3, 3)) == 0
    gt = [((0, 0, 10, 10), "TOTAL"), ((20, 0, 30, 10), "9.00")]
    pred = [((0, 0, 10, 11), "TOTAL"), ((0, 0, 10, 10), "TOTAL"), ((20, 0, 30, 10), "9.0O")]
    assert word_matches(pred, gt) == 1  # one GT word cannot be matched twice; text must be exact
    assert word_matches(pred, gt, text=False) == 2
    assert word_matches([((0, 0, 10, 30), "TOTAL")], gt) == 0  # IoU 1/3 < 0.5
    assert word_f1(1, 3, 2) == {"precision": 1 / 3, "recall": 0.5, "f1": 0.4}


def test_ctc_forward_equals_torch_ctc_loss():
    import torch

    from training.metrics import ctc_scores

    rng = np.random.default_rng(0)
    T, C, blank = 32, 8, 7
    for _ in range(100):
        logp = torch.randn(T, C, dtype=torch.float64).log_softmax(-1)
        L = int(rng.integers(1, 15))
        w = rng.integers(0, 3 if rng.random() < 0.3 else blank, L).tolist()  # some with repeats
        want = -torch.nn.functional.ctc_loss(
            logp[:, None], torch.tensor([w]), torch.tensor([T]), torch.tensor([L]),
            blank=blank, reduction="none",
        )  # fmt: skip
        got = ctc_scores(logp.numpy(), [w, [0]], blank)[0]  # padded beside a 1-char word
        assert np.isclose(got, want.item(), atol=1e-4) or (np.isinf(got) and np.isinf(want.item()))
    assert ctc_scores(np.log(np.full((2, 3), 1 / 3)), [[0, 0]], 2)[0] == -np.inf  # needs 3 frames


def test_lexicon_decode_folds_case_and_ignores_lexicon_order():
    from training.metrics import lexicon_decode

    vocab = "abAB"
    blank = len(vocab)

    def frames(path):  # near-one-hot logits along a path
        lg = np.full((len(path), len(vocab) + 1), -5.0)
        lg[np.arange(len(path)), path] = 5.0
        return lg

    # "ab" written in mixed case: a, blank, B  ->  upper-case lexicon word "AB"
    lg = np.stack([frames([0, blank, 3]), frames([2, 2, 1])])
    lex = [["BA", "AB", "B"], ["A", "AB", "BB"]]
    assert lexicon_decode(lg, lex, vocab) == ["AB", "AB"]
    rng = np.random.default_rng(1)
    rand = rng.normal(size=(20, 6, len(vocab) + 1))
    lexs = [["A", "B", "AB", "BA", "AA", "BAB"]] * 20
    first = lexicon_decode(rand, lexs, vocab)
    for perm in ([lx[1:] + lx[:1] for lx in lexs], [lx[::-1] for lx in lexs]):  # GT first -> last
        assert lexicon_decode(rand, perm, vocab) == first
    tie = np.zeros((1, 4, len(vocab) + 1))  # every word scores the same per length
    assert lexicon_decode(tie, [["B", "A"]], vocab) == lexicon_decode(tie, [["A", "B"]], vocab)


def test_label_audit_picks_flags_then_confident_agreement_only():
    from training.label_audit import pick

    names, gts = ["t/a", "t/b", "t/c", "t/d", "t/e"], ["SALE", "Open", "BANK", "CAFE", "PARK"]
    a = [("sale", 0.99), ("OPEN", 0.99), ("BAMK", 0.95), ("CAKE", 0.97), ("PARR", 0.99)]
    b = [("SALE", 0.99), ("open", 0.99), ("BAMK", 0.92), ("CAKE", 0.5), ("PARK!", 0.99)]
    rows = pick(names, gts, {"t/a"}, a, b)
    # t/a: flagged; t/b: same word case-folded; t/c: agree + confident; t/d: one unsure; t/e: disagree
    assert [(r["name"], r["reason"]) for r in rows] == [
        ("t/a", "rule flag"),
        ("t/c", "models agree"),
    ]


def _tiny_onnx(path, tensors: dict, meta):
    """y = x + A + B ...: one Add per initializer, stored in the given order."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    names, nodes, prev = list(tensors), [], "x"
    for i, n in enumerate(names):
        nodes.append(helper.make_node("Add", [prev, n], [f"t{i}"]))
        prev = f"t{i}"
    g = helper.make_graph(
        nodes, "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2])],
        [helper.make_tensor_value_info(prev, TensorProto.FLOAT, [2])],
        [numpy_helper.from_array(np.asarray(v, np.float32), n) for n, v in tensors.items()],
    )  # fmt: skip
    m = helper.make_model(g)
    helper.set_model_props(m, meta)
    onnx.save(m, str(path))
    return f"onnx:{path}"


def test_weights_digest_ignores_metadata_and_names_but_not_values(tmp_path):
    """Found in review: the test-once guard keyed on file bytes, so re-exporting the same weights
    with new metadata looked like a new model."""
    from training.evaluate import model_id, weights_digest

    a = _tiny_onnx(tmp_path / "a.onnx", {"W": [1, 2], "V": [5, 6]}, {"weights": "run1"})
    # same weights, new metadata, renamed and stored in the other order (order matters)
    b = _tiny_onnx(tmp_path / "b.onnx", {"V2": [5, 6], "W2": [1, 2]}, {"weights": "re-exported"})
    c = _tiny_onnx(tmp_path / "c.onnx", {"W": [1, 3], "V": [5, 6]}, {"weights": "run1"})
    assert model_id(a)[1] != model_id(b)[1]  # the file hash changes ...
    assert weights_digest(a) == weights_digest(b) != weights_digest(c)  # ... the weights do not


def test_test_split_is_refused_by_file_or_weights_hash_and_after_a_crash(
    tmp_path, monkeypatch, capsys
):
    from training import evaluate

    monkeypatch.setattr(evaluate, "model_id", lambda spec: ("t", "a" * 64))
    monkeypatch.setattr(evaluate, "weights_digest", lambda spec: "b" * 64)
    monkeypatch.setattr(evaluate, "TEST_LOG", tmp_path / "test_runs.log")
    for line, why in [
        (f"{'a' * 64}\t{'c' * 64}\tdone", "already scored"),  # same file
        (f"{'z' * 64}\t{'b' * 64}\tdone", "already scored"),  # same weights, new file
        (f"{'a' * 64}\t{'b' * 64}\tstarted", "never finished"),  # crashed mid-run: still a look
    ]:
        evaluate.TEST_LOG.write_text(line + "\t2026-12-24T00:00:00\tonnx:m.onnx\n")
        assert evaluate.main(["--model", "onnx:m.onnx", "--split", "test"]) == 1
        assert why in capsys.readouterr().err


def test_cluster_ci_equals_score_and_widens_when_crops_share_a_photo():
    from training.metrics import SUM_METRICS, cluster_ci, sum_columns

    rng = np.random.default_rng(2)
    preds = ["word" if x else "ward" for x in rng.random(300) < 0.8] + ["wordy", ""]
    ps = per_sample(preds, ["word"] * 302)
    one_each = cluster_ci(sum_columns(ps), np.arange(302), SUM_METRICS, n_boot=2000)
    for m, (v, lo, hi) in one_each.items():
        assert v == pytest.approx(float(METRICS[m](ps))) and lo <= v <= hi
    # 30 photos of 10 crops that all fail or pass together: far fewer independent samples
    tied = per_sample([("word" if p % 5 else "ward") for p in range(30) for _ in range(10)],
                      ["word"] * 300)  # fmt: skip
    w = {}
    for name, clusters in (("crops", np.arange(300)), ("photos", np.repeat(np.arange(30), 10))):
        v, lo, hi = cluster_ci(sum_columns(tied), clusters, SUM_METRICS, n_boot=2000)["acc"]
        w[name] = hi - lo
    assert w["photos"] > 2.5 * w["crops"]
    # paired against itself: no difference on any resample
    d = cluster_ci(sum_columns(ps), np.arange(302), SUM_METRICS, ref=sum_columns(ps), n_boot=500)
    assert all(t == (0.0, 0.0, 0.0) for t in d.values())


def test_tau_precision_recall_coverage_and_risk_coverage():
    from training.metrics import cluster_ci
    from training.test_report import TAU_METRICS, risk_coverage

    conf = np.array([0.99, 0.95, 0.9, 0.85, 0.8, 0.79, 0.7, 0.6, 0.5, 0.4])
    exact = np.array([1, 1, 1, 0, 1, 1, 0, 1, 0, 0], bool)
    kept = conf >= 0.8  # 5 kept, 4 of them right; 6 right in all
    cols = {"kept": kept, "hit": exact & kept, "n": np.ones(10)}
    r = cluster_ci(cols, np.arange(10), TAU_METRICS, n_boot=200)
    assert [r[k][0] for k in ("precision", "recall", "coverage")] == pytest.approx([0.8, 0.4, 0.5])
    rc = risk_coverage(conf, exact)
    assert rc["risk_at_coverage"]["30%"] == 0.0
    assert rc["risk_at_coverage"]["40%"] == 0.25
    assert rc["risk_at_coverage"]["100%"] == 0.4
    cum = np.cumsum(~exact) / np.arange(1, 11)
    assert rc["aurc"] == round(float(cum.mean()), 4)


def _review(path, rows):
    path.write_text("name,label,decision,new_label\n" + "".join(f"{r}\n" for r in rows))
    return path


def test_audited_labels_need_every_row_decided(tmp_path):
    from training.test_report import audited_labels, frozen_labels_sha

    ok = _review(tmp_path / "ok.csv", ["a.png,X,keep,", "b.png,Y,relabel,Y.", "c.png,Z,Drop,"])
    assert audited_labels(ok) == {"b.png": "Y.", "c.png": None}
    assert len(frozen_labels_sha(ok)) == 64
    for bad in (["a.png,X,,"], ["a.png,X,relabel,"], ["a.png,X,maybe,"]):
        with pytest.raises(SystemExit, match="unfinished"):
            audited_labels(_review(tmp_path / "bad.csv", bad))
    with pytest.raises(SystemExit, match="no label review"):
        audited_labels(tmp_path / "missing.csv")


def test_test_run_needs_the_frozen_review_and_logs_its_sha(tmp_path, monkeypatch, capsys):
    from training import evaluate, test_report

    monkeypatch.setattr(evaluate, "model_id", lambda spec: ("t", "a" * 64))
    monkeypatch.setattr(evaluate, "weights_digest", lambda spec: "b" * 64)
    log = tmp_path / "test_runs.log"
    monkeypatch.setattr(evaluate, "TEST_LOG", log)
    monkeypatch.setattr(test_report, "TEST_LOG", log)
    monkeypatch.setattr(test_report, "AUDITED", _review(tmp_path / "r.csv", ["a.png,X,,"]))
    assert evaluate.main(["--model", "onnx:m.onnx", "--split", "test"]) == 1
    assert "label review unfinished" in capsys.readouterr().err and not log.exists()

    _review(test_report.AUDITED, ["a.png,X,keep,"])
    (tmp_path / "test_views.json").write_text('{"T0": ["a.png"]}')
    monkeypatch.setattr(evaluate, "OUT", tmp_path)  # no labels.jsonl: stops right after the log
    with pytest.raises(FileNotFoundError):
        evaluate.main(["--model", "onnx:m.onnx", "--split", "test"])
    assert test_report.logged_labels_sha("a" * 64) == test_report.frozen_labels_sha()


def test_test_runs_share_one_label_review_and_skip_docTR_crnn_twins(tmp_path, monkeypatch, capsys):
    from training import evaluate, test_report

    monkeypatch.setattr(evaluate, "model_id", lambda spec: ("t", "a" * 64))
    monkeypatch.setattr(evaluate, "weights_digest", lambda spec: "b" * 64)
    monkeypatch.setattr(evaluate, "TEST_LOG", tmp_path / "test_runs.log")
    monkeypatch.setattr(test_report, "AUDITED", _review(tmp_path / "r.csv", ["a.png,X,keep,"]))
    other = f"{'z' * 64}\t{'y' * 64}\tdone\t2026-12-24T00:00:00\tonnx:a.onnx\tlabels={'0' * 64}\n"
    evaluate.TEST_LOG.write_text(other)  # model A looked under a review that has since changed
    assert evaluate.main(["--model", "onnx:m.onnx", "--split", "test"]) == 1
    assert "label review changed" in capsys.readouterr().err
    assert evaluate.main(["--model", "doctr:crnn_vgg16_bn", "--split", "test"]) == 1
    assert "ONNX export" in capsys.readouterr().err


def test_review_saved_by_excel_with_a_bom_still_reads(tmp_path):
    from training.test_report import audited_labels

    p = tmp_path / "r.csv"
    p.write_bytes(b"\xef\xbb\xbfname,label,decision,new_label\r\nb.png,Y,relabel,Y.\r\n")
    assert audited_labels(p) == {"b.png": "Y."}
    p.write_text("file,decision\nb.png,keep\n")
    with pytest.raises(SystemExit, match="columns"):
        audited_labels(p)


def test_risk_coverage_takes_0_1_ints_like_bools():
    from training.test_report import risk_coverage

    conf, exact = np.array([0.9, 0.8, 0.7, 0.6]), np.array([1, 1, 0, 1])
    assert risk_coverage(conf, exact) == risk_coverage(conf, exact.astype(bool))
    assert risk_coverage(conf, exact)["risk_at_coverage"]["100%"] == 0.25


def test_engine_fingerprint_ignores_the_tau_value_only():
    from training import ledger

    src = (ROOT / "src" / "ocr_engine" / "engine.py").read_bytes()
    changed = ledger.TAU_DEFAULT.sub(rb"\g<1>0.75", src)
    assert changed != src and ledger.without_tau(changed) == ledger.without_tau(src)
    assert ledger.without_tau(src.replace(b"crop_pad: float = 0.1", b"crop_pad: float = 0.2")) != (
        ledger.without_tau(src)
    )
    with pytest.raises(RuntimeError, match="found 0"):
        ledger.without_tau(b"x = 1\n")


def test_cord_test_is_refused_for_a_scored_engine_or_system(tmp_path, monkeypatch):
    from ocr_engine import EngineConfig
    from training import cord_eval

    monkeypatch.setattr(cord_eval, "TAU", tmp_path / "tau.json")
    monkeypatch.setattr(cord_eval, "LOG", tmp_path / "cord_test_runs.log")
    tau = EngineConfig().tau
    cord_eval.TAU.write_text(json.dumps({"engine": "E", "tau": tau}))
    assert cord_eval.refusal("E", "K") is None
    assert "not tuned on this engine" in cord_eval.refusal("E2", "K")
    cord_eval.TAU.write_text(json.dumps({"engine": "E", "tau": tau + 0.05}))
    assert "differs" in cord_eval.refusal("E", "K")
    cord_eval.TAU.write_text(json.dumps({"engine": "E", "tau": tau}))
    cord_eval.LOG.write_text(
        "E0\tK\tstarted\tt\nE0\tK\tdone\tt\n"
    )  # same models, edited code or config
    assert "already scored" in cord_eval.refusal("E", "K")
    cord_eval.LOG.write_text("E\tK0\tstarted\tt\n")  # crashed before any number
    assert "never finished" in cord_eval.refusal("E", "K")


def test_d_rule_checks_point_the_right_way():
    from training.d_rule import checks

    good = checks((-0.003, -0.005, -0.001), (0.001, -0.002, 0.004), (0.01, 0.002, 0.02), 1.0)
    assert all(good.values())
    bad = checks((-0.003, -0.005, 0.0), (0.001, -0.002, 0.006), (0.01, 0.0, 0.02), 2.5)
    assert not any(bad.values())
