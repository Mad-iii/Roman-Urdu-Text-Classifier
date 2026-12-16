"""Compare two approaches on the messages they were both scored on.

    python src/compare.py results/llm_gpt-oss-120b_predictions.csv results/tfidf_lr_predictions.csv

Prints macro F1 for each and the paired bootstrap difference (first minus second). If the interval
contains 0, the gap cannot be told apart from sampling noise on that many messages.
"""
import json, sys
import pandas as pd
from common import L2I, macro_f1, paired_bootstrap_diff

a_path, b_path = sys.argv[1], sys.argv[2]
a, b = (pd.read_csv(p).set_index("i") for p in (a_path, b_path))
common = a.index.intersection(b.index)
if len(common) == 0:
    raise SystemExit("No messages in common.")
a, b = a.loc[common], b.loc[common]
assert (a.y_true == b.y_true).all(), "The two files disagree on the true labels."

y, pa, pb = (x.map(L2I).to_numpy() for x in (a.y_true, a.y_pred, b.y_pred))
res = {
    "n_messages": int(len(common)),
    "a": a_path, "macro_f1_a": round(macro_f1(y, pa), 4),
    "b": b_path, "macro_f1_b": round(macro_f1(y, pb), 4),
    **{k: (round(v, 4) if isinstance(v, float) else [round(x, 4) for x in v])
       for k, v in paired_bootstrap_diff(y, pa, pb).items()},
}
res["gap_distinguishable_from_noise"] = not (res["ci95"][0] <= 0 <= res["ci95"][1])
print(json.dumps(res, indent=2))
