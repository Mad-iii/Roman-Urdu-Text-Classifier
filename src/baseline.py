import time, pandas as pd
from common import summarize, L2I
from tfidf import build

tr, te = pd.read_csv("data/train.csv", keep_default_na=False), pd.read_csv("data/test.csv", keep_default_na=False)
pipe = build("char_lr")
pipe.fit(tr.text, tr.label.map(L2I))

lat = []
for t in te.text[:300]:
    s = time.perf_counter(); pipe.predict([t]); lat.append((time.perf_counter() - s) * 1000)

pred = pipe.predict(te.text)
HOURLY = 0.05  # assumed CPU $/hour, state this in README
cost = (sum(lat) / len(lat) / 1000) * 1000 / 3600 * HOURLY
summarize("tfidf_lr", te.label.map(L2I), pred, lat, cost)
