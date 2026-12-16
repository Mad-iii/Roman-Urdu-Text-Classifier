"""Train the classical model on the training split and save it for the service.

    python src/train_baseline.py            # uses the config chosen by baseline_search.py, else char_lr
    python src/train_baseline.py char_lr    # or name one explicitly
"""
import json, os, sys, joblib, pandas as pd
from sklearn.metrics import f1_score
from common import LABELS, L2I
from tfidf import CONFIGS, build

name = sys.argv[1] if len(sys.argv) > 1 else None
if name is None:
    name = "char_lr"
    if os.path.exists("results/tfidf_search.json"):
        name = json.load(open("results/tfidf_search.json"))["selected"]
if name not in CONFIGS:
    raise SystemExit(f"Unknown config {name!r}. Choose from {list(CONFIGS)}")

tr, va = (pd.read_csv(f"data/{n}.csv", keep_default_na=False) for n in ("train", "val"))
model = build(name).fit(tr.text, tr.label.map(L2I))
val_f1 = float(f1_score(va.label.map(L2I), model.predict(va.text), average="macro"))

os.makedirs("models", exist_ok=True)
joblib.dump({"model": model, "labels": LABELS, "config": name, "validation_macro_f1": round(val_f1, 4)},
            "models/tfidf.joblib")
print(f"saved models/tfidf.joblib  config={name}  validation macro F1={val_f1:.4f}")
