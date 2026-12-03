import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from gradienttrace.metrics import attack_metrics, binary_detection_metrics, sliced_report


def test_perfect_separation():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.4, 0.6, 0.9])
    m = binary_detection_metrics(y, p)
    assert abs(m["auroc"] - 1.0) < 1e-9
    assert abs(m["auprc"] - 1.0) < 1e-9
    assert m["accuracy"] == 1.0
    assert m["tpr_at_fpr_0.01"] == 1.0
    assert 0.0 <= m["ece"] <= 1.0


def test_single_class_is_nan():
    m = binary_detection_metrics(np.array([1, 1, 1]), np.array([0.2, 0.5, 0.9]))
    assert m["n"] == 3
    assert np.isnan(m["auroc"])


def test_sliced_report_keys():
    y = np.array([0, 1, 0, 1])
    p = np.array([0.2, 0.8, 0.4, 0.7])
    report = sliced_report(y, p, {"generator": np.array(["human", "a", "human", "a"])})
    assert "overall" in report
    assert "generator:a" in report
    assert report["generator:a"]["n"] == 2


def test_attack_metrics_pairs_and_slices():
    originals = {"a": 0.99, "b": 0.20, "c": 0.95}
    paras = [
        {"para_of": "a", "genre": "news", "prob": 0.90},
        {"para_of": "b", "genre": "news", "prob": 0.10},
        {"para_of": "c", "genre": "reviews", "prob": 0.80},
        {"para_of": "gone", "genre": "news", "prob": 0.99},
    ]
    out = attack_metrics(originals, paras, 0.88)
    assert out["n"] == 3
    assert out["n_missing_original"] == 1
    assert abs(out["tpr_at_cut"] - 1 / 3) < 1e-9
    # a was caught and survived; c was caught and did not, so survival is one of two
    assert abs(out["survival_at_cut"] - 0.5) < 1e-9
    assert out["slices"]["news"]["n"] == 2
    assert abs(out["slices"]["news"]["tpr_at_cut"] - 0.5) < 1e-9
    assert out["slices"]["reviews"]["survival_at_cut"] == 0.0


def test_attack_metrics_cut_boundary_is_flagged():
    out = attack_metrics({"a": 0.88}, [{"para_of": "a", "genre": "news", "prob": 0.88}], 0.88)
    assert out["tpr_at_cut"] == 1.0
    assert out["survival_at_cut"] == 1.0


def test_attack_metrics_empty_slice():
    out = attack_metrics({}, [{"para_of": "x", "prob": 0.9}], 0.5)
    assert out["n"] == 0
    assert out["n_missing_original"] == 1
    assert out["tpr_at_cut"] is None
    assert out["slices"] == {}


if __name__ == "__main__":
    test_perfect_separation()
    test_single_class_is_nan()
    test_sliced_report_keys()
    print("metrics tests OK")
