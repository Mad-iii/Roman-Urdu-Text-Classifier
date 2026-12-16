"""Choose among the classical configurations on the validation set, then score the winner on the
test set once. Writes results/tfidf_search.json with every candidate's validation score."""
import json, time, pandas as pd
from sklearn.metrics import f1_score
from common import L2I, summarize
from tfidf import CONFIGS, build

tr, va, te = (pd.read_csv(f"data/{n}.csv", keep_default_na=False) for n in ("train", "val", "test"))
ytr, yva, yte = tr.label.map(L2I), va.label.map(L2I), te.label.map(L2I)

val_scores = {}
for name in CONFIGS:
    m = build(name).fit(tr.text, ytr)
    val_scores[name] = round(float(f1_score(yva, m.predict(va.text), average="macro")), 4)
    print(f"{name:14s} validation macro F1 {val_scores[name]}")

best = max(val_scores, key=val_scores.get)
print("selected on validation:", best)
m = build(best).fit(tr.text, ytr)
lat = []
for t in te.text[:300]:
    s = time.perf_counter(); m.predict([t]); lat.append((time.perf_counter() - s) * 1000)
pred = m.predict(te.text)
cost = (sum(lat) / len(lat) / 1000) * 1000 / 3600 * 0.05
summarize(f"tfidf_{best}", yte, pred, lat, cost, {"selected_on": "validation macro F1", "validation_scores": val_scores})
with open("results/tfidf_search.json", "w") as f:
    json.dump({"selected": best, "validation_macro_f1": val_scores}, f, indent=2)
