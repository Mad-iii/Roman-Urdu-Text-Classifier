import numpy as np
import pytest
from sklearn.metrics import f1_score

from common import (LABELS, bootstrap_ci, confusion, macro_f1, paired_bootstrap_diff, parse_label, per_class)


def _data(n=400, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 3, n)
    pred = np.where(rng.random(n) < 0.7, y, rng.integers(0, 3, n))
    return y, pred


def test_macro_f1_matches_sklearn():
    for seed in range(5):
        y, p = _data(seed=seed)
        assert macro_f1(y, p) == pytest.approx(f1_score(y, p, average="macro"))


def test_macro_f1_handles_a_class_never_predicted():
    y = np.array([0, 1, 2, 2])
    p = np.array([0, 1, 1, 1])
    assert macro_f1(y, p) == pytest.approx(f1_score(y, p, average="macro", zero_division=0))


def test_bootstrap_interval_contains_estimate_and_narrows_with_more_data():
    y, p = _data(300)
    lo, hi = bootstrap_ci(y, p, n=500)
    assert lo <= macro_f1(y, p) <= hi
    y2, p2 = _data(3000)
    lo2, hi2 = bootstrap_ci(y2, p2, n=500)
    assert (hi2 - lo2) < (hi - lo)


def test_paired_diff_of_identical_predictions_is_zero():
    y, p = _data()
    r = paired_bootstrap_diff(y, p, p, n=200)
    assert r["diff"] == 0 and r["ci95"] == [0.0, 0.0]


def test_paired_diff_detects_a_clear_gap():
    y, good = _data(1000)
    rng = np.random.default_rng(1)
    bad = np.where(rng.random(len(y)) < 0.4, y, rng.integers(0, 3, len(y)))
    r = paired_bootstrap_diff(y, good, bad, n=300)
    assert r["diff"] > 0 and r["ci95"][0] > 0


@pytest.mark.parametrize("text,expected", [
    ("positive", "positive"),
    (" Negative.\n", "negative"),
    ("The label is NEUTRAL", "neutral"),
    ("negative, though it could be positive", "negative"),   # earliest mention wins
    ("I am not sure", None),
    ("", None),
    (None, None),
])
def test_parse_label(text, expected):
    assert parse_label(text) == expected


def test_per_class_and_confusion_shapes():
    y = [0, 1, 2, 2, 1]
    p = [0, 1, 1, 2, 1]
    pc = per_class(y, p)
    assert set(pc) == set(LABELS) and pc["neutral"]["support"] == 2
    cm = confusion(y, p)["rows_are_true"]
    assert np.array(cm).sum() == 5 and cm[2][1] == 1


# --- text normalisation and the single-model SVC --------------------------------
def test_normalize_collapses_stretching_and_masks_noise():
    from tfidf import normalize
    assert normalize("Pyaaaaara Hai!!!!") == "pyaara hai!!"
    assert normalize("dekho https://x.co/a @ali bhai") == "dekho  url  @user  bhai"
    assert normalize("achaa acha") == "achaa acha"   # double letters are left alone


def test_softmax_svc_gives_valid_probabilities_and_matches_predict():
    import numpy as np
    import pandas as pd
    from common import L2I
    from tfidf import build
    tr = pd.read_csv("data/train.csv", keep_default_na=False).sample(1500, random_state=0)
    m = build("norm_svc").fit(tr.text, tr.label.map(L2I))
    texts = ["bohat acha hai", "bakwas service", "kal meeting hai"]
    P = m.predict_proba(texts)
    assert P.shape == (3, 3) and np.allclose(P.sum(1), 1) and (P >= 0).all()
    assert (P.argmax(1) == m.predict(texts)).all()
    assert m[-1].temperature_ > 0
